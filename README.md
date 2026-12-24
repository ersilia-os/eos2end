# GSGE Cyclic Peptide PAMPA Permeability

Predicts how well cyclic peptides cross an artificial membrane by passive diffusion (PAMPA assay). GSGE splits each peptide into fragments learned from data and reads them as a graph, adding seven 2D and 3D descriptors. Twelve graph convolutional networks, trained on PAMPA data from CycPeptMPDB, are averaged. The authors report a mean absolute error of 0.33 log units on 344 test peptides. Stereochemistry is ignored, so D and L variants cannot be told apart. Transfer to Caco-2 and RRCK cell assays is weak, and small molecules are out of scope. We added a fixed random seed to the 3D step.

This model was incorporated on 2026-12-24.
Last packaged on 2026-12-24.

## Information
### Identifiers
- **Ersilia Identifier:** `eos2end`
- **Slug:** `cyclic-peptide-permeability`

### Domain
- **Task:** `Annotation`
- **Subtask:** `Property calculation or prediction`
- **Biomedical Area:** `ADMET`
- **Target Organism:** `Any`
- **Tags:** `Permeability`, `Papp`, `ADME`, `Chemical graph model`

### Input
- **Input:** `Compound`
- **Input Dimension:** `1`

### Output
- **Output Dimension:** `1`
- **Output Consistency:** `Fixed`
- **Interpretation:** Predicted log10 PAMPA permeability (Papp, cm/s) from -8 to -4; higher values mean the cyclic peptide is more permeable.

Below are the **Output Columns** of the model:
| Name | Type | Direction | Description |
|------|------|-----------|-------------|
| pampa_logpapp | float | high | Predicted log10 of the apparent permeability (Papp in cm/s) of a cyclic peptide in the PAMPA assay from -8 to -4 |


### Source and Deployment
- **Source:** `Local`
- **Source Type:** `External`
- **DockerHub**: [https://hub.docker.com/r/ersiliaos/eos2end](https://hub.docker.com/r/ersiliaos/eos2end)
- **Docker Architecture:** `AMD64`, `ARM64`
- **S3 Storage**: [https://ersilia-models-zipped.s3.eu-central-1.amazonaws.com/eos2end.zip](https://ersilia-models-zipped.s3.eu-central-1.amazonaws.com/eos2end.zip)
- **Apptainer**: [https://models-sif.s3.eu-north-1.amazonaws.com/eos2end_v1.sif](https://models-sif.s3.eu-north-1.amazonaws.com/eos2end_v1.sif)

### Resource Consumption
- **Model Size (Mb):** `124`
- **Environment Size (Mb):** `1854`
- **Image Size (Mb):** `567.47`

**Computational Performance (seconds):**
- 10 inputs: `31.7`
- 100 inputs: `42.98`
- 10000 inputs: `-1`

### References
- **Source Code**: [https://github.com/CDDLeiden/GSGE-Benchmarking](https://github.com/CDDLeiden/GSGE-Benchmarking)
- **Publication**: [https://doi.org/10.1021/acs.jcim.6c01407](https://doi.org/10.1021/acs.jcim.6c01407)
- **Publication Type:** `Peer reviewed`
- **Publication Year:** `2026`
- **Ersilia Contributor:** [TiagoJanela](https://github.com/TiagoJanela)

### License
This package is licensed under a [GPL-3.0](https://github.com/ersilia-os/ersilia/blob/master/LICENSE) license. The model contained within this package is licensed under a [MIT](LICENSE) license.

**Notice**: Ersilia grants access to models _as is_, directly from the original authors, please refer to the original code repository and/or publication if you use the model in your research.


## Use
To use this model locally, you need to have the [Ersilia CLI](https://github.com/ersilia-os/ersilia) installed.
The model can be **fetched** using the following command:
```bash
# fetch model from the Ersilia Model Hub
ersilia fetch eos2end
```
Then, you can **serve**, **run** and **close** the model as follows:
```bash
# serve the model
ersilia serve eos2end
# generate an example file
ersilia example -n 3 -f my_input.csv
# run the model
ersilia run -i my_input.csv -o my_output.csv
# close the model
ersilia close
```

## About Ersilia
The [Ersilia Open Source Initiative](https://ersilia.io) is a tech non-profit organization fueling sustainable research in the Global South.
Please [cite](https://github.com/ersilia-os/ersilia/blob/master/CITATION.cff) the Ersilia Model Hub if you've found this model to be useful. Always [let us know](https://github.com/ersilia-os/ersilia/issues) if you experience any issues while trying to run it.
If you want to contribute to our mission, consider [donating](https://www.ersilia.io/donate) to Ersilia!
