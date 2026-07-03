# Neural Cellular Automata

A comprehensive implementation of Neural Cellular Automata (NCA) in Python, exploring the intersection of deep learning and artificial life. This project demonstrates how local interactions between cells, governed by neural networks, can lead to emergent and complex global behaviors.

## Overview

Neural Cellular Automata represent a class of models where the traditional, fixed rules of cellular state transitions are replaced by a learned neural network. By applying the same neural network to every cell in a grid based on its immediate neighbors, the system learns to self-organize, generating complex macro-level structures from simple, localized rules.

## Features

* **Neural Transition Rules:** Utilizes a custom neural network to dynamically define the update rule and state transitions for each cell.
* **Emergent Behavior:** Showcases how simple, localized cellular interactions naturally generate complex artificial life and self-organizing patterns.
* **Highly Customizable:** Designed for modularity and rapid experimentation. Easily modify grid sizes, neural network architectures, and state representations to create novel behaviors.

## Requirements

Ensure the following dependencies are installed to run the simulation:

* Python 3.x
* PyTorch or NumPy (depending on the specific model implementation)
* Matplotlib (for real-time rendering and visualization)

## Installation

Clone the repository to your local machine and navigate into the project directory:

```bash
git clone https://github.com/arsal-nia/Neural-Cellular-Automata.git
cd Neural-Cellular-Automata

```

## Usage

Execute the main script to initialize the environment, apply the neural transition rules, and start the simulation:

```bash
python main.py

```

## License

This project is open-source and freely available under the MIT License.
