# Board replacement after initial testing

This demo predicts one binary label from a short observation recorded before the decision. A label of `1` means a board was replaced immediately after initial testing. A later replacement alone does not count.

The bundled model was trained on **12 fictional examples**. The two demo inputs share the same initial symptom and action, but the retest outcomes differ. These examples check how the software works. They cannot establish accuracy on real repairs.

## Run the demo

From the repository root, use Python 3.11 or later. Prediction and tests use only the standard library.

```powershell
python experiment/demo/predict.py
python experiment/demo/test_demo.py
```

Look for a lower score for `demo-A` (link restored) than for `demo-B` (link still drops). The classifier uses a threshold of 0.5. Its scores are uncalibrated and should not be used to authorize a repair.

## Rebuild the synthetic model

In a Python environment with the training dependency installed, the script reads only the training split of [synthetic.csv](synthetic.csv) when fitting. It checks the standalone scorer against scikit-learn on all 14 examples before replacing `synthetic_model.json`.

```powershell
python -m pip install -r experiment/demo/requirements.txt
python experiment/demo/train.py
python experiment/demo/predict.py
```

The vectorizer lowercases the input and counts character sequences of length 2 to 4. It keeps sequences seen in at least two training examples, applies logarithmic term frequency and inverse document frequency, then normalizes each vector to unit length. A class-balanced logistic regression learns one coefficient per feature.

## Use a compatible local model

Pass a local JSON export and a UTF-8 file containing one observation formatted as it was during training. In PowerShell, set the two environment variables below to the corresponding file paths before running this command.

```powershell
python experiment/demo/predict.py --model "$env:REPAIR_MODEL" --input "$env:REPAIR_INPUT"
```

Keep these files outside the repository. Feature dictionaries can retain fragments of training text. The command reads the supplied files locally, prints only a score and predicted label for the observation, and leaves the bundled example unchanged.
