from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import os

from PIL import Image
from flask_executor import Executor
import torch
os.environ["KERAS_BACKEND"] = "torch"
import keras
import numpy as np
from chemprop import data, featurizers, models, nn
import chemprop
from lightning import pytorch as pl


app = Flask(__name__)

executor = Executor(app)

app.config['UPLOAD'] ='static/uploads'
img_path = 'static/uploads'
os.makedirs("static/prediction_model", exist_ok=True)
os.makedirs(img_path, exist_ok=True)
os.makedirs(img_path.replace("uploads", "predictions"), exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process_molecule', methods=['POST'])
def process_molecule():
    data = request.get_json()
    smiles = data.get('smiles')
    
    # This is where you'd plug in RDKit:
    featurizer = chemprop.featurizers.SimpleMoleculeMolGraphFeaturizer()
    mol = chemprop.data.MoleculeDatapoint.from_smi(smiles)
    dataset = chemprop.data.MoleculeDataset([mol], featurizer)
    loader = chemprop.data.build_dataloader(dataset)
    model = chemprop.models.MPNN.load_from_checkpoint("static/prediction_model/model.ckpt", map_location=torch.device('cpu'))
    trainer = pl.Trainer(
        logger=False,
        enable_progress_bar=True,
        accelerator="cpu",
        devices=1
    )
    with torch.inference_mode():
        prediction = round(trainer.predict(model, loader)[0].numpy().item(),2)
    # mol = Chem.MolFromSmiles(smiles)
    
    print(f"Server received SMILES: {smiles}")
    return jsonify({"status": "success", "received": prediction})


# @app.route("/", methods=['GET','POST'])
# def upload_image():
#     if request.method == 'GET':
#         os.system("rm -rf static/predictions/*")
        # os.system("rm -rf static/uploads/*")
#         return render_template('index.html')
#     if request.method == 'POST':
#         file = request.files['img']
#         filename = secure_filename(file.filename)
#         img = os.path.join(img_path, filename)
#         file.save(img)
#         executor.submit(prediction, img)
#         return redirect(url_for('display_prediction', img=img))
    

# @app.route('/prediction', methods=['GET', 'POST'])
# def prediction(img):
#     model = keras.saving.load_model(
#         'static/prediction_model/model.keras')
#     with Image.open(img) as im:
#         arr = np.asarray(im.resize((224,224)))
#     pred = model.predict(arr[np.newaxis,:,:,:])
#     result = round(pred.item()*100, 2)
#     pred_path = os.path.splitext(img.replace("uploads", "predictions"))[0] + '.txt'
#     threshold = 21.52
#     with open(pred_path, "w") as fp:
#         if result > threshold:
#             fp.write(f"This lesion is likely cancerous.")
#             fp.write("\n")
#             fp.write(f"Probability: {result}% | Threshold: {threshold}%")
#         else:
#             fp.write(f"This lesion is likely not cancerous.")
#             fp.write("\n")
#             fp.write(f"Probability: {result}% | Threshold: {threshold}%")
#         # fp.write(f"Prediction: {result:.2f}%")
#     return redirect(url_for('display_prediction', img=img))
    
# @app.route('/display_prediction', methods=['GET', 'POST'])
# def display_prediction():
#     img = request.args.get('img')
#     pred_path = os.path.splitext(img.replace("uploads", "predictions"))[0] + '.txt'
#     if os.path.exists(pred_path):
#         with open(pred_path, "r") as fp:
#             result = fp.readlines()
#     else:
#         result = 'Prediction in progress...'
#     return render_template('/result.html', img=img, result=result)


if __name__ == '__main__':

    app.run(host = '0.0.0.0', port=5050, debug=True)