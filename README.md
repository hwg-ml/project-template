# HWG-ML project templates

This repository supplies the [HWG-ML CLI](https://github.com/hwg-ml/cli) with
starter files and the Python package `hwg-ml-dependencies`.

| Course                | Extra  | Contents                                                            |
| --------------------- | ------ | ------------------------------------------------------------------- |
| Machine Learning      | `ml`   | Jupyter notebook, sample CSV, data analysis and scikit-learn        |
| Advanced Topics in IT | `atit` | GWDG API, LangChain and audio examples. MLX requires Apple Silicon. |

## Create a project

Install the CLI, Git and uv. Select **Create Project** in `hwg-ml` or run
`hwg-ml init`. Choose your course, name the project and review the setup
before confirming. The wizard installs dependencies and initializes Git by
default. If you skip installation, run `uv sync` inside the new directory.
