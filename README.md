## Lib LSTM: Cutting-Edge Library for Long Short Term Memory (LSTM) Networks in C.

Welcome to the C LSTM Library, your go-to solution for implementing Long Short Term Memory (LSTM) networks in C. This library provides a set of powerful tools and utilities to seamlessly integrate LSTM functionality into your C projects, enabling you to tackle complex deep learning tasks with ease.

Unlock the power of Long Short Term Memory networks in C with our high-performance library. Seamlessly implement advanced deep learning architectures for time-series analysis, natural language processing, and more. Empower your projects with state-of-the-art memory retention and predictive capabilities, thanks to our intuitive and efficient API.

- [LONG SHORT-TERM MEMORY](https://www.bioinf.jku.at/publications/older/2604.pdf)

### Features

- **Efficient Implementation**: Our library offers an efficient implementation of LSTM networks, optimized for performance and memory usage in C.
- **Flexibility**: Easily customize and adapt LSTM architectures to suit your specific project requirements.
- **Scalability**: Scale your deep learning models with ease, thanks to our library's scalability features.
- **Documentation**: Comprehensive documentation and examples are provided to help you get started quickly and easily.
- **Open Source**: The library is open source and actively maintained, allowing for community contributions and enhancements.

## Prerequisites

Before installing the LSTM Library, you must have the following libraries installed:

1. [**Lib Activation (libactivation)**](https://github.com/adrian-tech-enthusiast/libactivation?tab=readme-ov-file#installation) - Provides activation functions needed for neural networks. 
2. [**Lib Matrix Math (libmatrixmath)**](https://github.com/adrian-tech-enthusiast/libmatrixmath?tab=readme-ov-file#installation) - Offers high-performance matrix and vector operations crucial for LSTM computations.

### Getting Started

To get started with the C LSTM Library, simply clone the repository and follow the installation instructions provided in the `README.md` file. Once installed, explore the documentation and examples to start incorporating LSTM functionality into your C projects.

#### Example Usage

Binary Addition Task using LSTM, Learn to Add Numbers with an Encoder-Decoder LSTM Recurrent Neural Network

1. https://machinelearningmastery.com/learn-add-numbers-seq2seq-recurrent-neural-networks/
2. https://medium.com/vincents-blog/recurrent-neural-network-from-scratch-binary-addition-task-e2c7fb5ca37b
3. https://github.com/InFoCusp/lstm_deepdive/blob/master/Binary%20Addition%20using%20LSTM.ipynb
4. http://www.jackdermody.net/brightwire/article/Teaching_a_Recurrent_Neural_Net_Binary_Addition

Papers

1. Sequence to Sequence Learning with Neural Networks, 2014 [PDF] - https://proceedings.neurips.cc/paper_files/paper/2014/file/a14ac55a4f27472c5d894ec1c3c743d2-Paper.pdf
2. LSTM can Solve Hard Long Time Lag Problems [PDF] - https://proceedings.neurips.cc/paper_files/paper/1996/file/a4d2f0d23dcc84ce983ff9157f8b7f88-Paper.pdf
3. Learn to Execute, 2014 [PDF] - https://arxiv.org/pdf/1410.4615.pdf

```c
#include <stdio.h>
#include "lstm.h"

int main() {
    // Create LSTM model
    lstm_model_t* model = lstm_model_create(...);

    // Train the model
    lstm_model_train(model, ...);

    // Make predictions
    lstm_model_predict(model, ...);

    // Cleanup
    lstm_model_destroy(model);

    return 0;
}

```

### Contributions

Contributions to the C LSTM Library are welcome! Whether it's reporting issues, suggesting new features, or submitting pull requests, we appreciate any and all contributions from the community. Please refer to the `CONTRIBUTING.md` file for guidelines on how to contribute.

### License

This library is licensed under the `GNU General Public License v3.0` License. See the LICENSE file for details.
