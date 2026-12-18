// Runs in YouTube's MAIN world so it can read movie_player.getPlayerResponse()
// and window.ytInitialPlayerResponse, which are hidden from Chrome's isolated
// content script world. Communicates with content.js via window.postMessage.

(function () {
  const REQUEST_TYPE = "SPONSOR_SKIP_GET_CAPTION_TRACKS";
  const RESPONSE_TYPE = "SPONSOR_SKIP_CAPTION_TRACKS";
  const MAX_ATTEMPTS = 6;
  const RETRY_DELAY_MS = 150;

  function readPlayerResponseForVideo(videoId) {
    const player = document.querySelector("#movie_player");
    if (player && typeof player.getPlayerResponse === "function") {
      const response = player.getPlayerResponse();
      if (response && response.videoDetails && response.videoDetails.videoId === videoId) {
        return response;
      }
    }

    // Fallback for initial page load before movie_player exposes the response.
    // Ignored after SPA navigation because ytInitialPlayerResponse stays on the first video.
    if (typeof window.ytInitialPlayerResponse === "object" && window.ytInitialPlayerResponse !== null) {
      const initial = window.ytInitialPlayerResponse;
      if (initial.videoDetails && initial.videoDetails.videoId === videoId) {
        return initial;
      }
    }

    return null;
  }

  function extractCaptionTracks(playerResponse) {
    if (!playerResponse || !playerResponse.captions || !playerResponse.captions.playerCaptionsTracklistRenderer) {
      return [];
    }
    const tracks = playerResponse.captions.playerCaptionsTracklistRenderer.captionTracks;
    return Array.isArray(tracks) ? tracks : [];
  }

  function respondWithTracks(requestId, videoId, attempt) {
    const playerResponse = readPlayerResponseForVideo(videoId);
    if (playerResponse !== null) {
      window.postMessage(
        {
          type: RESPONSE_TYPE,
          requestId: requestId,
          videoId: videoId,
          ok: true,
          tracks: extractCaptionTracks(playerResponse),
        },
        "*"
      );
      return;
    }

    if (attempt + 1 < MAX_ATTEMPTS) {
      setTimeout(function () {
        respondWithTracks(requestId, videoId, attempt + 1);
      }, RETRY_DELAY_MS);
      return;
    }

    window.postMessage(
      {
        type: RESPONSE_TYPE,
        requestId: requestId,
        videoId: videoId,
        ok: false,
        tracks: [],
      },
      "*"
    );
  }

  window.addEventListener("message", function (event) {
    if (event.source !== window || !event.data || event.data.type !== REQUEST_TYPE) {
      return;
    }
    if (typeof event.data.videoId !== "string" || !event.data.videoId) {
      return;
    }
    respondWithTracks(event.data.requestId, event.data.videoId, 0);
  });
})();
