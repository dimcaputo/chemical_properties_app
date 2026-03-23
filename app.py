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
import pandas as pd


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
    loader = chemprop.data.build_dataloader(dataset, num_workers=os.cpu_count())
    model = chemprop.models.MPNN.load_from_checkpoint("static/prediction_model/model.ckpt", map_location=torch.device('cpu'))
    trainer = pl.Trainer(
        logger=False,
        enable_progress_bar=True,
        accelerator="cpu",
        devices=1
    )
    with torch.inference_mode():
        prediction = trainer.predict(model, loader)[0].numpy().ravel()
    
    units = [
        "D", "Bohr³", "eV", "eV", "eV", "Bohr²", "eV", 
        "eV", "eV", "eV", "eV", "cal/mol·K",
        "kcal/mol", "kcal/mol", "kcal/mol", "kcal/mol", 
        "GHz", "GHz", "GHz"
    ]

    labels = [
        "Dipole moment", "Isotropic polarizability", "HOMO energy", "LUMO energy",
        "Gap (HOMO-LUMO)", "Electronic spatial extent", "ZPVE", "Internal energy (0K)",
        "Internal energy (298.15K)", "Enthalpy (298K)", "Free energy (298K)", "Heat capacity (298K)",
        "Atomization (0K)", "Atomization U (298K)", "Atomization H (298K)", "Atomization G (298K)",
        "Rotational constant A", "Rotational constant B", "Rotational constant C"
    ]

    table_html = '<table class="prediction-table">'
    for i in range(len(labels)):
        table_html += f"""
            <tr>
                <td><strong>{labels[i]}</strong></td>
                <td>{prediction[i]:.4f} <small>{units[i]}</small></td>
            </tr>
        """
    table_html += "</table>"

    return jsonify({"received": table_html})

if __name__ == '__main__':

    app.run(host = '0.0.0.0', port=5050, debug=True)