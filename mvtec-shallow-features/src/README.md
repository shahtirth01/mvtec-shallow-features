# src/

Runner and evaluation code goes here. Move the working runner out of the Kaggle notebook into this folder so notebooks stay thin wrappers.

Runner contract (one call = one row in results CSV): `(model, category, seed, layers, tag)` -> metrics. Free memory and delete the checkpoint after every run.
