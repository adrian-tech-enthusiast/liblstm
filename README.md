# liblstm

A C library for long short-term memory (LSTM) networks: a cell that reads a sequence step by step
and keeps a memory of it, its training, and saving it to a file.

It is being built, and has no release yet. The functions may still change.

## Features

- **The cell:** the forget, input, candidate and output gates, with a forward pass over a whole
  sequence of any length.
- **Training:** the backward pass sends the error of each step back through all steps before it, so
  the cell learns what to remember. One update is one step of gradient descent.
- **Three kinds of output:** numbers with the mean squared error, yes or no with the binary
  cross-entropy, and classes with the cross-entropy.
- **Saving:** a cell is written to a JSON file and read back.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Sepp Hochreiter and Jürgen Schmidhuber, [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (1997) | the cell state that keeps a memory, and its input and output gates | `lstm_cell_forward()` |
| Felix Gers, Jürgen Schmidhuber and Fred Cummins, [Learning to Forget: Continual Prediction with LSTM](https://doi.org/10.1162/089976600300015015) (2000) | the forget gate, which starts open | `lstm_cell_forward()`, `lstm_cell_create()` |
| Xavier Glorot and Yoshua Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010), equation 16 | the range of the first weights | `lstm_cell_create()` |
| Rafal Jozefowicz, Wojciech Zaremba and Ilya Sutskever, [An Empirical Exploration of Recurrent Network Architectures](https://proceedings.mlr.press/v37/jozefowicz15.html) (2015) | the forget gate's first bias of 1 | `lstm_cell_create()` |

What is different from the paper of 1997: the gradient goes back through every step and every gate. The
paper cuts it off at the gates.

## Requirements

You need a C compiler, such as `gcc` or `clang`.

## Installation

There is no release to download yet. Clone the repository, then build the library and run its tests:

```bash
git clone https://github.com/adrian-tech-enthusiast/liblstm
cd liblstm
.github/build.sh
```

The library is then in `bin/`. To install it with its header, run `.github/build.sh install`, which
writes to `/usr/local`, or to the folder in `PREFIX`. The libraries it needs are listed in
[`.github/deps.txt`](.github/deps.txt) with their versions. The build downloads them, and a program
that uses liblstm needs them installed.

## Usage

### Example

It makes a cell, runs a sequence of two steps through it, and prints the output of each step. The
first weights come from a generator that you pass, here one that always returns 0.75, so the run is the
same every time.

```c
#include <lstm.h>
#include <stdio.h>
#include <stdlib.h>

// A generator that always returns 0.75. A matrix starts with weights from -r to
// r, so each weight is then r / 2.
static double always_the_same(void *state) {
  (void) state;
  return 0.75;
}

int main(void) {
  // Room for two steps, two inputs and one output a step, a memory of four
  // values, and a learning rate of 0.1.
  struct lstm_cell *cell = lstm_cell_create(2, 2, 1, 4, 0.1, always_the_same, NULL);
  struct vector *inputs[] = {vector_create(2), vector_create(2)};
  int status = EXIT_FAILURE;
  if (cell != NULL && inputs[0] != NULL && inputs[1] != NULL && vector_fill(inputs[0], 1.0) == 0 && vector_fill(inputs[1], 0.5) == 0) {
    status = lstm_cell_forward(cell, inputs, 2) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  for (int step = 0; status == EXIT_SUCCESS && step < 2; step++) {
    printf("step %d: ", step + 1);
    vector_println(cell->timestamps[step]->output);
  }
  vector_destroy(inputs[0]);
  vector_destroy(inputs[1]);
  lstm_cell_destroy(cell);
  return status;
}
```

### Compiling

Save an example as `my_program.c`, and link it with the library:

```bash
gcc -o my_program my_program.c -llstm -lmatrixmath_serializer -ljson -lfile -lstr -lmatrixmath -llogger -lallocator -lm
```

## API

Each function is described in [`include/lstm.h`](include/lstm.h):

| Function | What it does |
|---|---|
| `lstm_cell_create()`, `lstm_cell_reset()`, `lstm_cell_destroy()` | make a cell, set the states before its first step to zero, and free it |
| `lstm_cell_forward()` | runs a sequence through the cell |
| `lstm_cell_backward()`, `lstm_cell_update_trainable_params()` | compute the gradients, and apply them |
| `lstm_cell_train()`, `lstm_cell_training_result_print()`, `lstm_cell_training_result_destroy()` | do one training step, and print and free its result |
| `lstm_serialize()`, `lstm_unserialize()` | write a cell as text, and read it |
| `lstm_file_save()`, `lstm_file_open()` | the same, for a file |
| `lstm_cell_print()` | prints a cell |

A cell's output is a number. For yes or no, or for classes, set the cell's `output_kind` to
`LSTM_OUTPUT_YES_NO` or `LSTM_OUTPUT_CLASS` before the first sequence.

A function that refuses its arguments returns 1 or `NULL`, and changes no weight. It logs the reason
through [liblogger](https://github.com/adrian-tech-enthusiast/liblogger), which stays silent until your
program says where the messages go.

## References

- Sepp Hochreiter and Jürgen Schmidhuber, "LSTM can Solve Hard Long Time Lag Problems" (1996).
  <https://proceedings.neurips.cc/paper_files/paper/1996/file/a4d2f0d23dcc84ce983ff9157f8b7f88-Paper.pdf>
- Ilya Sutskever, Oriol Vinyals and Quoc V. Le, "Sequence to Sequence Learning with Neural Networks"
  (2014).
  <https://proceedings.neurips.cc/paper_files/paper/2014/file/a14ac55a4f27472c5d894ec1c3c743d2-Paper.pdf>
- Wojciech Zaremba and Ilya Sutskever, "Learning to Execute" (2014).
  <https://arxiv.org/abs/1410.4615>

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

## License

This library is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
