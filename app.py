from flask import Flask, render_template, request, jsonify
from inference_sdk import InferenceHTTPClient
import base64
from io import BytesIO
from PIL import Image
from dotenv import load_dotenv
import os

load_dotenv()

app = Flask(__name__)

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.environ.get("ROBOFLOW_API_KEY")
)

@app.route("/")
def home():
    return render_template("index.html")

descriptions = {
    "Agaricus augustus - Edible":
        "Agaricus augustus. Biasanya diklasifikasikan sebagai jamur yang dapat dimakan, dikenal karena tudung besar bersisik dan aroma seperti almond.",

    "Amanita muscaria - Inedible":
        "Amanita muscaria. Jamur yang tidak dapat dimakan/beracun, biasanya merah atau oranye dengan bercak putih. Jangan dimakan.",

    "Galerina marginata - Inedible":
        "Galerina marginata. Jamur berbahaya yang tidak dapat dimakan yang dapat mengandung amatoksin mematikan. Jangan dimakan.",

    "Grifola frondosa - Edible":
        "Grifola frondosa. Biasanya dapat dimakan, tumbuh dalam kelompok frond di dekat pohon.",

    "Hericium erinaceus - Edible":
        "Hericium erinaceus. Jamur putih seperti surai singa, edible dan dikenal karena manfaat kesehatannya.",

    "Omphalotus olivascens - Inedible":
        "Omphalotus olivascens. Tidak dapat dimakan/beracun dan dapat menyebabkan sakit perut parah. Jangan dimakan."
}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["image"]

    # hapus base64 header
    img_data = data.split(",")[1]

    # convert ke image
    image = Image.open(BytesIO(base64.b64decode(img_data)))
    file_path = "capture.jpg"
    image.save(file_path)

    # kirim ke Roboflow
    result = client.run_workflow(
        workspace_name="bootcamp-project-dgppe",
        workflow_id="detect-count-and-visualize-2",
        images={"image": file_path}
    )

    result_item = result[0]

    prediction = result_item["predictions"]["predictions"][0]

    species = prediction["class"]
    confidence = prediction["confidence"]

    status = "Dapat Dimakan" if "Edible" in species else "Tidak Dapat Dimakan"

    description = descriptions.get(species, "Deskripsi tidak tersedia.")

    # 🔥 INI BAGIAN PENTING (bounding box image)
    bbox_image = result_item.get("output_image")
    print("API KEY:", os.environ.get("ROBOFLOW_API_KEY"))
    return jsonify({
        "species": species,
        "confidence": round(confidence * 100, 2),
        "status": status,
        "description": description,
        "image": bbox_image  # 👈 kirim ke frontend
    })




if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)