from fastapi import FastAPI, HTTPException

import cache
import keyword_detector
import transcript

app = FastAPI(title="Sponsor Skip backend")


# "@app.get(...)" is a decorator: it registers the function below as the handler
# for this URL. "{video_id}" in the path is passed in as the function argument.
@app.get("/segments/{video_id}")
def get_segments(video_id: str):
    method = keyword_detector.METHOD_NAME

    cached_segments = cache.get_cached_segments(video_id, method)
    if cached_segments is not None:
        return build_response(video_id, method, cached_segments)

    try:
        snippets = transcript.fetch_transcript(video_id)
    except transcript.TranscriptUnavailableError as error:
        # Not cached on purpose: a transcript may become available later.
        raise HTTPException(status_code=404, detail="No transcript available: " + str(error))

    segments = keyword_detector.detect_segments(snippets)
    # An empty list is cached too: "no sponsor found" is a real result.
    cache.save_segments(video_id, method, segments)
    return build_response(video_id, method, segments)


def build_response(video_id, method, segments):
    # FastAPI turns the returned dict into JSON automatically.
    return {"video_id": video_id, "method": method, "segments": segments}
