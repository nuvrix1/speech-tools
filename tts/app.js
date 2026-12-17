const form = document.querySelector("form");
const button = form.querySelector("button");
const player = document.querySelector("audio");
const download = document.querySelector("a");
const error = document.querySelector("[role=alert]");
form.addEventListener("submit", async event => {
  event.preventDefault();
  error.hidden = true;
  button.disabled = true;
  try {
    const response = await fetch("/api/synthesize", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(Object.fromEntries(new FormData(form))),
    });
    if (!response.ok) {
      error.textContent = await response.text();
      error.hidden = false;
      return;
    }
    const wav = URL.createObjectURL(await response.blob());
    if (player.src) URL.revokeObjectURL(player.src);
    player.src = download.href = wav;
    player.hidden = download.hidden = false;
  } catch {
    error.textContent = "Check the local server connection and retry.";
    error.hidden = false;
  } finally {
    button.disabled = false;
  }
});
button.disabled = false;
