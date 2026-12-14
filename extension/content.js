// v1: one hard-coded test video with one hard-coded sponsor segment.
// In v2 these values will come from the backend.
const TEST_VIDEO_ID = "EFaaIQ3Dv4E";
const SEGMENT_START_SECONDS = 625;
const SEGMENT_END_SECONDS = 741;

const HIDDEN_CLASS = "sponsor-skip-hidden";

// The video element we already attached our listener to.
// Remembered so we never attach the same listener twice.
let videoWithListener = null;
let skipButton = null;

function getCurrentVideoId() {
  // URLSearchParams parses the "?v=...&t=..." part of the URL for us.
  const params = new URLSearchParams(window.location.search);
  return params.get("v");
}

function showButton() {
  skipButton.classList.remove(HIDDEN_CLASS);
}

function hideButton() {
  if (skipButton === null) {
    return;
  }
  skipButton.classList.add(HIDDEN_CLASS);
}

function createSkipButton(player, video) {
  const button = document.createElement("button");
  button.textContent = "Skip sponsor";
  button.className = "sponsor-skip-button " + HIDDEN_CLASS;

  button.addEventListener("click", function () {
    video.currentTime = SEGMENT_END_SECONDS;
    hideButton();
  });

  // Inside the player (not <body>) so the button is still visible in fullscreen.
  player.appendChild(button);
  return button;
}

function onTimeUpdate(event) {
  const video = event.target;

  // YouTube reuses the same <video> element when you navigate to another video,
  // so this listener keeps firing there too. Check the URL every time.
  if (getCurrentVideoId() !== TEST_VIDEO_ID) {
    hideButton();
    return;
  }

  const isInSegment =
    video.currentTime >= SEGMENT_START_SECONDS &&
    video.currentTime < SEGMENT_END_SECONDS;

  if (isInSegment) {
    showButton();
  } else {
    hideButton();
  }
}

function setUp() {
  if (getCurrentVideoId() !== TEST_VIDEO_ID) {
    hideButton();
    return;
  }

  const player = document.querySelector("#movie_player");
  const video = document.querySelector("video.html5-main-video");
  if (player === null || video === null) {
    // Player not rendered yet; the next "yt-navigate-finish" will try again.
    return;
  }

  if (videoWithListener === video) {
    return;
  }

  // If YouTube ever swaps in a new <video> element, drop the old button
  // so we never end up with two buttons.
  if (skipButton !== null) {
    skipButton.remove();
  }

  skipButton = createSkipButton(player, video);
  // "timeupdate" fires about 4 times per second while the video plays.
  video.addEventListener("timeupdate", onTimeUpdate);
  videoWithListener = video;
}

// YouTube is a single-page app: clicking a video does not reload the page.
// "yt-navigate-finish" is YouTube's own event that fires after each navigation.
document.addEventListener("yt-navigate-finish", setUp);
setUp();
