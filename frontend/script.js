document.getElementById('uploadBtn').addEventListener('click', async () => {
  const fileInput = document.getElementById('imageInput');
  const file = fileInput.files[0];

  if (!file) {
    alert('Please upload an image.');
    return;
  }

  // Preview image
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById('preview').innerHTML =
      `<img src="${e.target.result}" alt="Preview" />`;
  };
  reader.readAsDataURL(file);

  // Send to Flask backend
  const formData = new FormData();
  formData.append('file', file);

  const resultDiv = document.getElementById('result');
  resultDiv.innerHTML = "⏳ Predicting...";

  try {
    const response = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      body: formData
    });

    const data = await response.json();
    resultDiv.innerHTML = `Prediction: <b>${data.label}</b><br>Confidence: ${data.confidence.toFixed(2)}%`;
  } catch (err) {
    resultDiv.innerHTML = "❌ Error connecting to backend.";
  }
});
