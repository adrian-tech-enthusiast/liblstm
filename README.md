# liblstm

A C library for long short-term memory (LSTM) networks: a cell that reads a sequence step by step
and keeps a memory of it, its training, and saving it to a file.

It is being built, and has no release yet. The functions may still change.

## Features

- **The cell:** the forget, input, candidate and output gates, with a forward pass over a whole
  sequence.
- **Training:** the backward pass through the steps, and the update of the weights.
- **Saving:** a cell is written to a JSON file and read back.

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

It makes a cell for a sequence of two steps, runs the sequence through it, and prints the output of
each step. The initial weights come from a generator that you pass, here one that always
returns 0.5, so the run is the same every time.

```c
#include <lstm.h>
#include <stdio.h>
#include <stdlib.h>

// A generator that always returns 0.5, so the initial weights are all 0.5.
static double always_half(void *state) {
  (void) state;
  return 0.5;
}

int main(void) {
  // Two steps, two inputs and one output a step, a memory of four values, and
  // a learning rate of 0.1.
  struct lstm_cell *cell = lstm_cell_create(2, 2, 1, 4, 0.1, always_half, NULL);
  struct vector *inputs[] = {vector_create(2), vector_create(2)};
  int status = EXIT_FAILURE;
  if (cell != NULL && inputs[0] != NULL && inputs[1] != NULL && lstm_cell_init(cell) == 0 && vector_fill(inputs[0], 0.0) == 0 && vector_fill(inputs[1], 1.0) == 0) {
    status = lstm_cell_forward(cell, inputs) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  for (int step = 0; status == EXIT_SUCCESS && step < cell->units; step++) {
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
gcc -o my_program my_program.c -llstm -lmatrixmath_serializer -ldataset -ljson -lfile -lstr -lmatrixmath -lm -lallocator
```

## API

Each function is described in [`include/lstm.h`](include/lstm.h):

| Function | What it does |
|---|---|
| `lstm_cell_create()`, `lstm_cell_init()`, `lstm_cell_reset()`, `lstm_cell_destroy()` | make a cell, prepare its steps, clear its memory, and free it |
| `lstm_cell_forward()` | runs a sequence through the cell |
| `lstm_cell_backward()`, `lstm_cell_update_trainable_params()` | compute the gradients, and apply them |
| `lstm_cell_train()`, `lstm_cell_training_result_print()`, `lstm_cell_training_result_destroy()` | do one training step, and print and free its result |
| `lstm_serialize()`, `lstm_unserialize()` | write a cell as text, and read it |
| `lstm_file_save()`, `lstm_file_open()` | the same, for a file |
| `lstm_cell_print()` | prints a cell |

## References

- Sepp Hochreiter and Jürgen Schmidhuber, "Long Short-Term Memory" (1997).
  <https://www.bioinf.jku.at/publications/older/2604.pdf>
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
