import asyncio
import logging
import os
import random
import re
import uuid
from collections import deque
from typing import Any, AsyncGenerator, Optional

import requests
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from ytmusicapi import YTMusic

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("alexa-yt")

BASE_URL = os.getenv("BASE_URL", "https://alexa.tu-dominio.com").rstrip("/")
PROXY_URL = os.getenv("PROXY_URL", "").strip()

CHUNK_SIZE = 64 * 1024  # 64 KB
ALEXA_LOOKUP_TIMEOUT = 6.5  # Mantener la respuesta total bajo el límite de 8s de Alexa
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

app = FastAPI(title="Alexa YouTube Audio Skill", version="1.0.0")

# Estado ligero en memoria por dispositivo/usuario para colas, historial, repetición y reanudación
playback_history: dict[str, deque[str]] = {}
last_played: dict[str, dict[str, Any]] = {}
user_queues: dict[str, deque[dict[str, str]]] = {}
track_history_stack: dict[str, list[dict[str, str]]] = {}
loop_mode: dict[str, bool] = {}


def create_ytmusic_client() -> YTMusic:
    """Inicializa YTMusic en español y enrutado por PROXY_URL si está definido."""
    session = requests.Session()
    if PROXY_URL:
        # Usar socks5h:// para resolver DNS también a través de WARP
        requests_proxy = (
            PROXY_URL.replace("socks5://", "socks5h://", 1)
            if PROXY_URL.startswith("socks5://")
            else PROXY_URL
        )
        session.proxies.update({"http": requests_proxy, "https": requests_proxy})
    return YTMusic(requests_session=session, language="es")


ytmusic = create_ytmusic_client()


def get_client_key(payload: dict[str, Any]) -> str:
    """Identifica el dispositivo (o usuario) para llevar historial y pausa/reanudación."""
    system = payload.get("context", {}).get("System", {})
    device_id = system.get("device", {}).get("deviceId")
    if device_id:
        return device_id
    user_id = system.get("user", {}).get("userId")
    return user_id or "default"


def remember_track(
    client_key: str,
    track: dict[str, str],
    offset_ms: int = 0,
    push_history: bool = True,
) -> None:
    clean_track = {
        "video_id": track["video_id"],
        "title": track["title"],
        "artist": track.get("artist", ""),
    }
    history = playback_history.setdefault(client_key, deque(maxlen=25))
    if clean_track["video_id"] not in history:
        history.append(clean_track["video_id"])
    last_played[client_key] = {**clean_track, "offset_ms": offset_ms}
    if push_history:
        stack = track_history_stack.setdefault(client_key, [])
        if not stack or stack[-1]["video_id"] != clean_track["video_id"]:
            stack.append(clean_track)
            if len(stack) > 50:
                del stack[:-50]


def parse_track(item: dict[str, Any], fallback_artist: str = "") -> Optional[dict[str, str]]:
    video_id = item.get("videoId")
    if not video_id or not VIDEO_ID_RE.match(video_id):
        return None
    title = item.get("title") or "Canción de YouTube"
    artists = item.get("artists") or []
    artist_names = [a.get("name", "") for a in artists if isinstance(a, dict) and a.get("name")]
    artist = ", ".join(artist_names) or fallback_artist
    return {"video_id": video_id, "title": title, "artist": artist}


def get_slot_value(intent: dict[str, Any], slot_name: str) -> str:
    value = intent.get("slots", {}).get(slot_name, {}).get("value")
    return value.strip() if isinstance(value, str) else ""


def format_track_label(track: dict[str, Any]) -> str:
    title = track.get("title") or "esta canción"
    artist = track.get("artist") or ""
    return f"{title} de {artist}" if artist else title


def search_song(query: str) -> Optional[dict[str, str]]:
    """Busca primero canciones en YouTube Music y hace fallback a videos."""
    for search_filter in ("songs", "videos"):
        try:
            results = ytmusic.search(query, filter=search_filter, limit=5)
        except Exception as exc:
            logger.warning("Error buscando '%s' (filter=%s): %s", query, search_filter, exc)
            continue
        for item in results:
            track = parse_track(item)
            if track:
                return track
    return None


def search_album(query: str) -> Optional[dict[str, Any]]:
    """Busca un álbum en YouTube Music y obtiene todas sus canciones."""
    try:
        results = ytmusic.search(query, filter="albums", limit=3)
    except Exception as exc:
        logger.warning("Error buscando álbum '%s': %s", query, exc)
        return None

    for item in results:
        browse_id = item.get("browseId")
        if not browse_id:
            continue
        try:
            album = ytmusic.get_album(browse_id)
        except Exception as exc:
            logger.warning("Error obteniendo álbum %s: %s", browse_id, exc)
            continue

        album_title = album.get("title") or item.get("title") or query
        album_artists = album.get("artists") or item.get("artists") or []
        album_artist = ", ".join(
            a.get("name", "")
            for a in album_artists
            if isinstance(a, dict) and a.get("name")
        )

        tracks: list[dict[str, str]] = []
        for raw_track in album.get("tracks") or []:
            track = parse_track(raw_track, fallback_artist=album_artist)
            if track:
                tracks.append(track)

        if tracks:
            return {
                "title": album_title,
                "artist": album_artist,
                "tracks": tracks,
            }

    return None


def search_playlist(query: str) -> Optional[dict[str, Any]]:
    """Busca una playlist en YouTube Music (con fallback a community_playlists) y obtiene hasta 30 canciones."""
    for search_filter in ("playlists", "community_playlists"):
        try:
            results = ytmusic.search(query, filter=search_filter, limit=5)
        except Exception as exc:
            logger.warning(
                "Error buscando playlist '%s' (filter=%s): %s",
                query,
                search_filter,
                exc,
            )
            continue

        for item in results:
            browse_id = item.get("browseId")
            if not browse_id:
                continue
            try:
                playlist = ytmusic.get_playlist(browse_id, limit=30)
            except Exception as exc:
                logger.warning("Error obteniendo playlist %s: %s", browse_id, exc)
                continue

            playlist_title = playlist.get("title") or item.get("title") or query
            tracks: list[dict[str, str]] = []
            for raw_track in playlist.get("tracks") or []:
                track = parse_track(raw_track)
                if track:
                    tracks.append(track)

            if tracks:
                return {
                    "title": playlist_title,
                    "tracks": tracks[:30],
                }

    return None


def get_related_song(video_id: str, exclude_ids: set[str]) -> Optional[dict[str, str]]:
    """Obtiene la siguiente canción relacionada desde la watch playlist de YTMusic."""
    try:
        watch = ytmusic.get_watch_playlist(videoId=video_id, limit=12)
    except Exception as exc:
        logger.warning("Error obteniendo relacionadas para %s: %s", video_id, exc)
        return None

    tracks = watch.get("tracks") or []
    fallback_track: Optional[dict[str, str]] = None

    for item in tracks:
        track = parse_track(item)
        if not track or track["video_id"] == video_id:
            continue
        if fallback_track is None:
            fallback_track = track
        if track["video_id"] not in exclude_ids:
            return track

    return fallback_track


def build_speech_response(
    speech: str,
    reprompt: Optional[str] = None,
    should_end_session: bool = True,
) -> dict[str, Any]:
    response: dict[str, Any] = {
        "outputSpeech": {"type": "PlainText", "text": speech},
        "shouldEndSession": should_end_session,
    }
    if reprompt:
        response["reprompt"] = {
            "outputSpeech": {"type": "PlainText", "text": reprompt}
        }
    return {"version": "1.0", "response": response}


def build_audio_play_response(
    video_id: str,
    title: str,
    artist: str = "",
    play_behavior: str = "REPLACE_ALL",
    speech: Optional[str] = None,
    expected_previous_token: Optional[str] = None,
    offset_ms: int = 0,
    include_end_session: bool = True,
) -> dict[str, Any]:
    token = f"{video_id}:{uuid.uuid4().hex[:8]}"
    stream: dict[str, Any] = {
        "token": token,
        "url": f"{BASE_URL}/stream/{video_id}",
        "offsetInMilliseconds": max(0, int(offset_ms)),
    }
    if play_behavior == "ENQUEUE" and expected_previous_token:
        stream["expectedPreviousToken"] = expected_previous_token

    directive: dict[str, Any] = {
        "type": "AudioPlayer.Play",
        "playBehavior": play_behavior,
        "audioItem": {
            "stream": stream,
            "metadata": {
                "title": title,
                "subtitle": artist or "YouTube Music",
            },
        },
    }

    response: dict[str, Any] = {"directives": [directive]}
    if speech:
        response["outputSpeech"] = {"type": "PlainText", "text": speech}
    if include_end_session:
        response["shouldEndSession"] = True

    return {"version": "1.0", "response": response}


def build_audio_stop_response(speech: Optional[str] = None) -> dict[str, Any]:
    response: dict[str, Any] = {
        "directives": [{"type": "AudioPlayer.Stop"}],
        "shouldEndSession": True,
    }
    if speech:
        response["outputSpeech"] = {"type": "PlainText", "text": speech}
    return {"version": "1.0", "response": response}


def build_empty_response() -> dict[str, Any]:
    return {"version": "1.0", "response": {}}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/alexa")
async def alexa_webhook(request: Request) -> dict[str, Any]:
    payload = await request.json()
    req = payload.get("request", {})
    req_type = req.get("type", "")
    client_key = get_client_key(payload)

    logger.info("Alexa request type=%s", req_type)

    if req_type == "LaunchRequest":
        return build_speech_response(
            speech="Bienvenido a La Rockola. ¿Qué canción, álbum o playlist quieres escuchar?",
            reprompt="Puedes decir, por ejemplo, pon Bohemian Rhapsody o pon el álbum Abbey Road.",
            should_end_session=False,
        )

    if req_type == "IntentRequest":
        intent = req.get("intent", {})
        intent_name = intent.get("name", "")
        logger.info("Alexa intent=%s", intent_name)

        if intent_name == "PlaySongIntent":
            query = get_slot_value(intent, "query")
            if not query:
                return build_speech_response(
                    speech="No entendí qué canción quieres escuchar. Dime el nombre de la canción o del artista.",
                    reprompt="¿Qué canción quieres que ponga?",
                    should_end_session=False,
                )

            try:
                track = await asyncio.wait_for(
                    asyncio.to_thread(search_song, query),
                    timeout=ALEXA_LOOKUP_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error("Timeout buscando '%s'", query)
                return build_speech_response(
                    speech="Tardé demasiado en buscar esa canción. Intenta de nuevo en un momento."
                )

            if not track:
                return build_speech_response(
                    speech=f"No encontré resultados para {query}. Intenta con otro nombre.",
                    reprompt="¿Qué otra canción te gustaría escuchar?",
                    should_end_session=False,
                )

            user_queues.setdefault(client_key, deque()).clear()
            loop_mode[client_key] = False
            remember_track(client_key, track, offset_ms=0)
            return build_audio_play_response(
                video_id=track["video_id"],
                title=track["title"],
                artist=track["artist"],
                play_behavior="REPLACE_ALL",
                speech=f"Reproduciendo {format_track_label(track)}.",
                include_end_session=True,
            )

        if intent_name == "QueueSongIntent":
            query = get_slot_value(intent, "query")
            if not query:
                return build_speech_response(
                    speech="No entendí qué canción quieres agregar a la cola.",
                    reprompt="¿Qué canción quieres encolar?",
                    should_end_session=False,
                )

            try:
                track = await asyncio.wait_for(
                    asyncio.to_thread(search_song, query),
                    timeout=ALEXA_LOOKUP_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error("Timeout buscando '%s' para la cola", query)
                return build_speech_response(
                    speech="Tardé demasiado en buscar esa canción para agregarla a la cola.",
                    should_end_session=True,
                )

            if not track:
                return build_speech_response(
                    speech=f"No encontré resultados para {query} para agregar a la cola.",
                    should_end_session=True,
                )

            user_queues.setdefault(client_key, deque()).append(track)
            return build_speech_response(
                speech=f"Agregué {format_track_label(track)} a la cola.",
                should_end_session=True,
            )

        if intent_name == "PlayAlbumIntent":
            query = get_slot_value(intent, "query")
            if not query:
                return build_speech_response(
                    speech="No entendí qué álbum quieres escuchar. Dime el nombre del álbum.",
                    reprompt="¿Qué álbum quieres que ponga?",
                    should_end_session=False,
                )

            try:
                album = await asyncio.wait_for(
                    asyncio.to_thread(search_album, query),
                    timeout=ALEXA_LOOKUP_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error("Timeout buscando álbum '%s'", query)
                return build_speech_response(
                    speech="Tardé demasiado en buscar ese álbum. Intenta de nuevo en un momento."
                )

            if not album:
                return build_speech_response(
                    speech=f"No encontré el álbum {query}. Intenta con otro nombre.",
                    reprompt="¿Qué otro álbum o canción te gustaría escuchar?",
                    should_end_session=False,
                )

            tracks = album["tracks"]
            first_track = tracks[0]
            queue = user_queues.setdefault(client_key, deque())
            queue.clear()
            queue.extend(tracks[1:])
            loop_mode[client_key] = False
            remember_track(client_key, first_track, offset_ms=0)

            speech_text = (
                f"Reproduciendo el álbum {album['title']} de {album['artist']}."
                if album["artist"]
                else f"Reproduciendo el álbum {album['title']}."
            )
            return build_audio_play_response(
                video_id=first_track["video_id"],
                title=first_track["title"],
                artist=first_track["artist"],
                play_behavior="REPLACE_ALL",
                speech=speech_text,
                include_end_session=True,
            )

        if intent_name == "PlayPlaylistIntent":
            query = get_slot_value(intent, "query")
            if not query:
                return build_speech_response(
                    speech="No entendí qué playlist quieres escuchar. Dime el nombre o género de la playlist.",
                    reprompt="¿Qué playlist quieres que ponga?",
                    should_end_session=False,
                )

            try:
                playlist = await asyncio.wait_for(
                    asyncio.to_thread(search_playlist, query),
                    timeout=ALEXA_LOOKUP_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error("Timeout buscando playlist '%s'", query)
                return build_speech_response(
                    speech="Tardé demasiado en buscar esa playlist. Intenta de nuevo en un momento."
                )

            if not playlist:
                return build_speech_response(
                    speech=f"No encontré ninguna playlist para {query}. Intenta con otro nombre.",
                    reprompt="¿Qué otra playlist o canción te gustaría escuchar?",
                    should_end_session=False,
                )

            tracks = playlist["tracks"]
            first_track = tracks[0]
            queue = user_queues.setdefault(client_key, deque())
            queue.clear()
            queue.extend(tracks[1:])
            loop_mode[client_key] = False
            remember_track(client_key, first_track, offset_ms=0)

            return build_audio_play_response(
                video_id=first_track["video_id"],
                title=first_track["title"],
                artist=first_track["artist"],
                play_behavior="REPLACE_ALL",
                speech=f"Reproduciendo la playlist {playlist['title']}.",
                include_end_session=True,
            )

        if intent_name == "AMAZON.NextIntent":
            next_track: Optional[dict[str, str]] = None
            queue = user_queues.get(client_key)
            if queue:
                next_track = queue.popleft()
            else:
                current_token = payload.get("context", {}).get("AudioPlayer", {}).get("token", "")
                token_video_id = current_token.split(":", 1)[0] if current_token else ""
                saved = last_played.get(client_key)
                current_video_id = (
                    saved["video_id"]
                    if saved and VIDEO_ID_RE.match(saved.get("video_id", ""))
                    else (token_video_id if VIDEO_ID_RE.match(token_video_id) else "")
                )
                if not current_video_id:
                    return build_speech_response(
                        speech="No hay una canción en reproducción para pasar a la siguiente.",
                        should_end_session=True,
                    )
                exclude_ids = set(playback_history.get(client_key, ()))
                exclude_ids.add(current_video_id)
                try:
                    next_track = await asyncio.wait_for(
                        asyncio.to_thread(get_related_song, current_video_id, exclude_ids),
                        timeout=ALEXA_LOOKUP_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.error("Timeout buscando siguiente canción para %s", current_video_id)
                    return build_speech_response(
                        speech="Tardé demasiado en buscar la siguiente canción. Intenta de nuevo.",
                        should_end_session=True,
                    )

            if not next_track:
                return build_speech_response(
                    speech="No encontré una siguiente canción en este momento.",
                    should_end_session=True,
                )

            remember_track(client_key, next_track, offset_ms=0)
            return build_audio_play_response(
                video_id=next_track["video_id"],
                title=next_track["title"],
                artist=next_track["artist"],
                play_behavior="REPLACE_ALL",
                speech=f"Reproduciendo {format_track_label(next_track)}.",
                include_end_session=True,
            )

        if intent_name == "AMAZON.PreviousIntent":
            stack = track_history_stack.get(client_key)
            if not stack or len(stack) < 2:
                return build_speech_response(
                    speech="No hay una canción anterior en el historial.",
                    should_end_session=True,
                )

            current_track = stack.pop()
            prev_track = stack[-1]
            user_queues.setdefault(client_key, deque()).appendleft(current_track)
            remember_track(client_key, prev_track, offset_ms=0, push_history=False)
            return build_audio_play_response(
                video_id=prev_track["video_id"],
                title=prev_track["title"],
                artist=prev_track["artist"],
                play_behavior="REPLACE_ALL",
                speech=f"Regresando a {format_track_label(prev_track)}.",
                include_end_session=True,
            )

        if intent_name == "AMAZON.LoopOnIntent":
            loop_mode[client_key] = True
            return build_speech_response(
                speech="Repetición activada para la canción actual.",
                should_end_session=True,
            )

        if intent_name == "AMAZON.LoopOffIntent":
            loop_mode[client_key] = False
            return build_speech_response(
                speech="Repetición desactivada.",
                should_end_session=True,
            )

        if intent_name == "NowPlayingIntent":
            current = last_played.get(client_key)
            if not current:
                return build_speech_response(
                    speech="No hay ninguna canción reproduciéndose en este momento.",
                    should_end_session=True,
                )
            return build_speech_response(
                speech=f"Está sonando {format_track_label(current)}.",
                should_end_session=True,
            )

        if intent_name == "ShuffleQueueIntent":
            queue = user_queues.get(client_key)
            if not queue:
                return build_speech_response(
                    speech="No hay canciones en la cola para mezclar.",
                    should_end_session=True,
                )
            if len(queue) == 1:
                return build_speech_response(
                    speech="Solo hay una canción en la cola.",
                    should_end_session=True,
                )
            items = list(queue)
            random.shuffle(items)
            queue.clear()
            queue.extend(items)
            return build_speech_response(
                speech=f"Listo, mezclé las {len(items)} canciones de la cola.",
                should_end_session=True,
            )

        if intent_name == "AMAZON.PauseIntent":
            audio_ctx = payload.get("context", {}).get("AudioPlayer", {})
            if client_key in last_played and "offsetInMilliseconds" in audio_ctx:
                last_played[client_key]["offset_ms"] = audio_ctx["offsetInMilliseconds"]
            return build_audio_stop_response()

        if intent_name == "AMAZON.ResumeIntent":
            saved = last_played.get(client_key)
            if not saved:
                return build_speech_response(
                    speech="No tengo ninguna canción pausada. Dime qué canción quieres escuchar.",
                    reprompt="¿Qué canción quieres que ponga?",
                    should_end_session=False,
                )
            return build_audio_play_response(
                video_id=saved["video_id"],
                title=saved["title"],
                artist=saved.get("artist", ""),
                play_behavior="REPLACE_ALL",
                offset_ms=saved.get("offset_ms", 0),
                include_end_session=True,
            )

        if intent_name in ("AMAZON.StopIntent", "AMAZON.CancelIntent"):
            return build_audio_stop_response(speech="Deteniendo la música.")

        if intent_name == "AMAZON.NavigateHomeIntent":
            return build_speech_response(
                speech="Estás en La Rockola. ¿Qué canción, álbum o playlist quieres escuchar?",
                reprompt="¿Qué te gustaría escuchar?",
                should_end_session=False,
            )

        if intent_name == "AMAZON.HelpIntent":
            return build_speech_response(
                speech=(
                    "En La Rockola puedes pedirme una canción, un álbum o una playlist, "
                    "agregar canciones a la cola, mezclar la cola, activar repetición o preguntar qué está sonando. "
                    "¿Qué quieres escuchar?"
                ),
                reprompt="¿Qué canción, álbum o playlist quieres escuchar?",
                should_end_session=False,
            )

        return build_speech_response(
            speech="No entendí esa petición. En La Rockola puedes decir pon seguido de una canción, un álbum o una playlist.",
            reprompt="¿Qué quieres escuchar?",
            should_end_session=False,
        )

    if req_type == "AudioPlayer.PlaybackNearlyFinished":
        current_token = req.get("token") or payload.get("context", {}).get("AudioPlayer", {}).get("token", "")
        current_video_id = current_token.split(":", 1)[0] if current_token else ""
        if not VIDEO_ID_RE.match(current_video_id):
            return build_empty_response()

        next_track: Optional[dict[str, str]] = None
        source = "related"

        if loop_mode.get(client_key, False):
            saved = last_played.get(client_key)
            if saved and saved.get("video_id") == current_video_id:
                next_track = {
                    "video_id": saved["video_id"],
                    "title": saved.get("title", "Canción de YouTube"),
                    "artist": saved.get("artist", ""),
                }
            else:
                next_track = {
                    "video_id": current_video_id,
                    "title": "Canción de YouTube",
                    "artist": "",
                }
            source = "loop"
        else:
            queue = user_queues.get(client_key)
            if queue:
                next_track = queue.popleft()
                source = "queue"
            else:
                exclude_ids = set(playback_history.get(client_key, ()))
                exclude_ids.add(current_video_id)
                try:
                    next_track = await asyncio.wait_for(
                        asyncio.to_thread(get_related_song, current_video_id, exclude_ids),
                        timeout=ALEXA_LOOKUP_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.error("Timeout buscando canción relacionada para %s", current_video_id)
                    return build_empty_response()
                source = "related"

        if not next_track:
            return build_empty_response()

        remember_track(client_key, next_track, offset_ms=0, push_history=(source != "loop"))
        logger.info(
            "Encolando (%s) video_id=%s (%s) tras %s",
            source,
            next_track["video_id"],
            next_track["title"],
            current_video_id,
        )
        # Los eventos de AudioPlayer NO deben incluir outputSpeech ni shouldEndSession
        return build_audio_play_response(
            video_id=next_track["video_id"],
            title=next_track["title"],
            artist=next_track["artist"],
            play_behavior="ENQUEUE",
            expected_previous_token=current_token,
            include_end_session=False,
        )

    if req_type == "AudioPlayer.PlaybackStopped":
        offset = req.get("offsetInMilliseconds")
        if client_key in last_played and offset is not None:
            last_played[client_key]["offset_ms"] = offset
        return build_empty_response()

    if req_type == "AudioPlayer.PlaybackFailed":
        logger.error("AudioPlayer.PlaybackFailed: %s", req.get("error"))
        return build_empty_response()

    return build_empty_response()


async def _drain_stderr(stream: Optional[asyncio.StreamReader], label: str) -> None:
    if stream is None:
        return
    try:
        while True:
            line = await stream.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                logger.warning("[%s] %s", label, text)
    except asyncio.CancelledError:
        pass


async def _terminate_process(proc: Optional[asyncio.subprocess.Process], name: str) -> None:
    if proc is None:
        return
    if proc.returncode is None:
        try:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            logger.warning("Forzando kill en %s (pid=%s)", name, proc.pid)
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
        except asyncio.CancelledError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            raise
        except ProcessLookupError:
            pass
    else:
        await proc.wait()


async def stream_youtube_audio(video_id: str) -> AsyncGenerator[bytes, None]:
    """Hace pipe de yt-dlp hacia ffmpeg y entrega MP3 en chunks de 64KB sin dejar zombis."""
    ytdlp_cmd = [
        "yt-dlp",
        "--no-playlist",
        "--no-progress",
        "--quiet",
        "-f",
        "bestaudio",
        "-o",
        "-",
    ]
    if PROXY_URL:
        ytdlp_cmd.extend(["--proxy", PROXY_URL])
    ytdlp_cmd.append(f"https://www.youtube.com/watch?v={video_id}")

    ffmpeg_cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-f",
        "mp3",
        "-ab",
        "128k",
        "-vn",
        "pipe:1",
    ]

    read_fd: Optional[int] = None
    write_fd: Optional[int] = None
    ytdlp_proc: Optional[asyncio.subprocess.Process] = None
    ffmpeg_proc: Optional[asyncio.subprocess.Process] = None
    stderr_tasks: list[asyncio.Task[None]] = []

    try:
        read_fd, write_fd = os.pipe()

        ytdlp_proc = await asyncio.create_subprocess_exec(
            *ytdlp_cmd,
            stdout=write_fd,
            stderr=asyncio.subprocess.PIPE,
        )
        os.close(write_fd)
        write_fd = None

        ffmpeg_proc = await asyncio.create_subprocess_exec(
            *ffmpeg_cmd,
            stdin=read_fd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        os.close(read_fd)
        read_fd = None

        stderr_tasks.append(asyncio.create_task(_drain_stderr(ytdlp_proc.stderr, "yt-dlp")))
        stderr_tasks.append(asyncio.create_task(_drain_stderr(ffmpeg_proc.stderr, "ffmpeg")))

        assert ffmpeg_proc.stdout is not None
        while True:
            chunk = await ffmpeg_proc.stdout.read(CHUNK_SIZE)
            if not chunk:
                break
            yield chunk
    finally:
        if write_fd is not None:
            os.close(write_fd)
        if read_fd is not None:
            os.close(read_fd)

        await _terminate_process(ffmpeg_proc, "ffmpeg")
        await _terminate_process(ytdlp_proc, "yt-dlp")

        for task in stderr_tasks:
            task.cancel()
        if stderr_tasks:
            await asyncio.gather(*stderr_tasks, return_exceptions=True)


@app.api_route("/stream/{video_id}", methods=["GET", "HEAD"])
async def stream_endpoint(video_id: str, request: Request) -> Response:
    if not VIDEO_ID_RE.match(video_id):
        raise HTTPException(status_code=400, detail="Invalid YouTube video_id")

    headers = {
        "Cache-Control": "no-store",
        "X-Accel-Buffering": "no",
    }

    if request.method == "HEAD":
        return Response(status_code=200, media_type="audio/mpeg", headers=headers)

    return StreamingResponse(
        stream_youtube_audio(video_id),
        media_type="audio/mpeg",
        headers=headers,
    )
