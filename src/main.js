import './style.css';

const video = document.getElementById('webcam');
const statusEl = document.getElementById('status');

async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: false,
    });
    video.srcObject = stream;
    statusEl.textContent = 'Webcam active';
  } catch (err) {
    statusEl.textContent = 'Camera error: ' + err.message;
    console.error(err);
  }
}

startWebcam();