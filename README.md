# liblstm

| C | Coverage |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/liblstm/actions/workflows/unit-tests.yml) |

A C library for long short-term memory (LSTM) networks: a model that reads a sequence step by step,
keeps a memory of it, and learns from its mistakes.

## Features

- **A model** that you create, train and ask with three functions. A sequence is a matrix with a row for
  each step. Sequences may have different lengths, and an answer may come at every step or only at the
  end.
- **Training:** the error of each step goes back through all steps before it, so the model learns what to
  remember. One update is one step of gradient descent with as many sequences as you like, and a limit for
  the length of its gradient.
- **Three kinds of output:** numbers with the mean squared error, yes or no with the binary
  cross-entropy, and classes with the cross-entropy.
- **No memory while it trains:** after the longest sequence, an update asks for none.
- **The cell** below the model, with its forget, input, candidate and output gates, for a program that
  wants to see each step.
- **An encoder-decoder:** two models that turn a sequence into another one, which may have another
  length, such as the question `12+30` into its answer `42`.
- **Saving:** a model or an encoder-decoder goes into a JSON file and comes back bit for bit, so that its
  training can go on.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Sepp Hochreiter and Jürgen Schmidhuber, [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (1997) | the cell state that keeps a memory, and its input and output gates | `lstm_cell_forward()` |
| Felix Gers, Jürgen Schmidhuber and Fred Cummins, [Learning to Forget: Continual Prediction with LSTM](https://doi.org/10.1162/089976600300015015) (2000) | the forget gate, which starts open | `lstm_cell_forward()`, `lstm_cell_create()` |
| Xavier Glorot and Yoshua Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010), equation 16 | the range of the first weights | `lstm_cell_create()` |
| Rafal Jozefowicz, Wojciech Zaremba and Ilya Sutskever, [An Empirical Exploration of Recurrent Network Architectures](https://proceedings.mlr.press/v37/jozefowicz15.html) (2015) | the forget gate's first bias of 1 | `lstm_cell_create()` |
| Razvan Pascanu, Tomas Mikolov and Yoshua Bengio, [On the difficulty of training recurrent neural networks](https://proceedings.mlr.press/v28/pascanu13.html) (2013), algorithm 1 | the limit for the length of the gradient | `lstm_model_train()` |
| Ilya Sutskever, Oriol Vinyals and Quoc V. Le, [Sequence to Sequence Learning with Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2014/file/a14ac55a4f27472c5d894ec1c3c743d2-Paper.pdf) (2014) | the encoder-decoder: one model reads, and another one writes from its last states | `struct lstm_pair` |

What is different from the paper of 1997: the gradient goes back through every step and every gate. The
paper cuts it off at the gates.

## Requirements

You need a C compiler, such as `gcc` or `clang`, and these libraries. They are all from the same author,
and [`.github/deps.txt`](.github/deps.txt) has the version of each:

| Library | What liblstm uses it for |
|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator) | memory |
| [liblogger](https://github.com/adrian-tech-enthusiast/liblogger) | the reason when something is refused |
| [libmatrixmath](https://github.com/adrian-tech-enthusiast/libmatrixmath) | vectors and matrices, also the ones that your program gives and gets |
| [libactivation](https://github.com/adrian-tech-enthusiast/libactivation), [libloss](https://github.com/adrian-tech-enthusiast/libloss) | the activation and loss functions; a header each, needed for the build only |
| [libstr](https://github.com/adrian-tech-enthusiast/libstr), [libfile](https://github.com/adrian-tech-enthusiast/libfile), [libjson](https://github.com/adrian-tech-enthusiast/libjson), [libmatrixmath_serializer](https://github.com/adrian-tech-enthusiast/libmatrixmath_serializer) | the file of a model |

The examples and the tests also use [libprng](https://github.com/adrian-tech-enthusiast/libprng) for their
random numbers, and the tests use [libtest](https://github.com/adrian-tech-enthusiast/libtest).

## Installation

The newest version is on the [releases page](https://github.com/adrian-tech-enthusiast/liblstm/releases).
After the libraries above, these commands install version 1.0.0:

1. Download the library and its header:

   ```bash
   VERSION=v1.0.0
   sudo curl -fL https://github.com/adrian-tech-enthusiast/liblstm/releases/download/$VERSION/liblstm.so -o /usr/local/lib/liblstm.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/liblstm/$VERSION/include/lstm.h -o /usr/local/include/lstm.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep liblstm.so
   ```

To put the library into your program instead, link `liblstm.a` from the same release, and after it
`libmatrixmath_serializer.a`, `libjson.a`, `libfile.a`, `libstr.a`, `libmatrixmath.a`, `liblogger.a` and
`liballocator.a`, in this order, and then `-lm`.

### Building it yourself

This is the shorter way when you have none of the libraries yet. Clone the repository, then build the
library and run its tests:

```bash
git clone https://github.com/adrian-tech-enthusiast/liblstm
cd liblstm
.github/build.sh
```

The build downloads the libraries above by itself, and puts liblstm into `bin/`. To install liblstm with
its header, and then the libraries that it needs, run:

```bash
sudo .github/build.sh install
sudo cp build/deps/unit-tests/lib/*.so /usr/local/lib/
sudo cp build/deps/unit-tests/include/*.h /usr/local/include/
sudo ldconfig
```

For another folder than `/usr/local`, set `PREFIX` for the first command, and copy to the same place.

## Usage

### Example

This program learns to add. It reads two numbers of 8 bits, one bit of each at a time, the lowest first,
and gives a bit of their sum at each step. It sees only sums and their answers, and has to find out by
itself that it must remember the carry. The random numbers come from
[libprng](https://github.com/adrian-tech-enthusiast/libprng), which liblstm itself doesn't need.

```c
#include <lstm.h>
#include <prng.h>
#include <stdio.h>
#include <stdlib.h>

// Two numbers of 8 bits, a sum of 9, and 500 updates with 16 sums each.
enum { STEPS = 9, SUMS = 16, UPDATES = 500, QUESTIONS = 4 };

// The sums for the end. The training never uses them.
static const int questions[QUESTIONS][2] = {{57, 101}, {255, 1}, {86, 170}, {199, 248}};

// The generator of liblstm's weights: a number in [0, 1) from libprng.
static double draw(void *state) {
  return prng_next_double(state);
}

// Draw two numbers that aren't one of the questions.
static void draw_numbers(struct prng *prng, int *a, int *b) {
  int is_question = 1;
  while (is_question) {
    *a = (int) prng_next_below(prng, 256);
    *b = (int) prng_next_below(prng, 256);
    is_question = 0;
    for (int i = 0; i < QUESTIONS; i++) {
      is_question |= *a == questions[i][0] && *b == questions[i][1];
    }
  }
}

// Write a number as a column, one bit in each row, the lowest first.
static void write_bits(struct matrix *matrix, int column, int number) {
  for (int step = 0; step < STEPS; step++) {
    matrix_set(matrix, step, column, (number >> step) & 1);
  }
}

// Ask the model for a sum. Each row of its answer is the probability that the
// bit is 1. A model that failed gives -1.
static int add(struct lstm_model *model, struct matrix *input, int a, int b) {
  write_bits(input, 0, a);
  write_bits(input, 1, b);
  struct matrix *output = lstm_model_predict(model, input);
  int sum = output == NULL ? -1 : 0;
  for (int step = 0; output != NULL && step < STEPS; step++) {
    sum += *matrix_get(output, step, 0) >= 0.5 ? 1 << step : 0;
  }
  matrix_destroy(output);
  return sum;
}

int main(void) {
  // Each step reads a bit of both numbers and gives a bit of the sum. The model
  // has to find out by itself that it must remember the carry.
  struct lstm_model_options options = {
    .input_size = 2,
    .states_size = 16,
    .output_size = 1,
    .output = LSTM_OUTPUT_YES_NO,
    .learning_rate = 4.0,
    .gradient_limit = 1.0,
  };
  struct prng *prng = prng_create(1);
  struct lstm_model *model = lstm_model_create(&options, draw, prng);
  struct matrix *inputs[SUMS];
  struct matrix *expected[SUMS];
  int status = prng == NULL || model == NULL;
  for (int i = 0; i < SUMS; i++) {
    inputs[i] = matrix_create(STEPS, 2);
    expected[i] = matrix_create(STEPS, 1);
    status |= inputs[i] == NULL || expected[i] == NULL;
  }

  // Train it.
  for (int update = 1; update <= UPDATES && status == 0; update++) {
    for (int i = 0; i < SUMS; i++) {
      int a = 0;
      int b = 0;
      draw_numbers(prng, &a, &b);
      write_bits(inputs[i], 0, a);
      write_bits(inputs[i], 1, b);
      write_bits(expected[i], 0, a + b);
    }
    double loss = 0.0;
    status = lstm_model_train(model, inputs, expected, SUMS, &loss);
    if (status == 0 && (update == 1 || update % 100 == 0)) {
      printf("update %3d: loss %.4f\n", update, loss);
    }
  }

  // Ask it for sums that it has never seen.
  for (int i = 0; i < QUESTIONS && status == 0; i++) {
    int a = questions[i][0];
    int b = questions[i][1];
    printf("%d + %d = %d\n", a, b, add(model, inputs[0], a, b));
  }
  for (int i = 0; i < SUMS; i++) {
    matrix_destroy(inputs[i]);
    matrix_destroy(expected[i]);
  }
  lstm_model_destroy(model);
  prng_destroy(prng);
  return status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
```

It prints how the loss falls, and then four sums that it has never seen:

```text
update   1: loss 0.6865
update 100: loss 0.6686
update 200: loss 0.3187
update 300: loss 0.0075
update 400: loss 0.0048
update 500: loss 0.0026
57 + 101 = 158
255 + 1 = 256
86 + 170 = 256
199 + 248 = 447
```

The seed is fixed, so it prints the same every time. On another machine the last digits of the loss can
differ. It takes 0.2 seconds on one core of an AMD Ryzen AI Max+ 395.

### A question and an answer of another length

A model gives its output while it reads. For `12+30` and the answer ` 42` that is too early: it has to
read the whole question first. A pair does that. Its encoder reads the question, and its decoder starts
from the encoder's last states and writes the answer, one character at a time:

```c
struct lstm_pair *pair = lstm_pair_create(&encoder, &decoder, draw, prng);
int status = lstm_pair_train(pair, questions, answers, BATCH_SIZE, &loss);
struct matrix *answer = lstm_pair_predict(pair, question, ANSWER_LENGTH);
lstm_pair_destroy(pair);
```

[`examples/add_text.c`](examples/add_text.c) is the whole program. It learns from 9,000 of the 10,000
sums of two numbers from 0 to 99, and then answers the other 1,000. With the seed 1 it ends with:

```text
2+71 =  73
59+17 =  76
29+44 =  73
84+28 = 112
4+67 =  71
996 of 1000 sums that it has never seen are right.
```

Another seed gives other first weights: `./add_text 2` gets 972 right. Of the seeds 1 to 10, nine get at
least 970, and the seed 5 gets 910. Each run takes about 20 seconds on one core of the same processor.

### Compiling

Save an example as `my_program.c`, and link it with the library:

```bash
gcc -o my_program my_program.c -llstm -lmatrixmath_serializer -ljson -lfile -lstr -lmatrixmath -llogger -lallocator -lm
```

Both examples also need `-lprng`.

## API

Each function is described in [`include/lstm.h`](include/lstm.h):

| Function | What it does |
|---|---|
| `lstm_model_create()`, `lstm_model_destroy()` | make a model from its options, and free it |
| `lstm_model_train()` | does one update with some sequences, and gives their mean loss before it |
| `lstm_model_predict()` | gives the output for each step of a sequence |
| `lstm_model_save()`, `lstm_model_open()` | write a model into a file, and make a model of the file |
| `lstm_pair_create()`, `lstm_pair_destroy()` | make an encoder-decoder from the options of its two models, and free it |
| `lstm_pair_train()` | does one update with some questions and their answers, and gives their mean loss before it |
| `lstm_pair_predict()` | gives the answer to a question, as many steps as you ask for |
| `lstm_pair_save()`, `lstm_pair_open()` | write an encoder-decoder into one file, and make an encoder-decoder of the file |
| `lstm_cell_create()`, `lstm_cell_reset()`, `lstm_cell_destroy()` | make a cell, set the states before its first step to zero, and free it |
| `lstm_cell_forward()` | runs a sequence through the cell |
| `lstm_cell_backward()`, `lstm_cell_update_trainable_params()` | compute the gradients, and apply them |
| `lstm_cell_train()`, `lstm_cell_training_result_print()`, `lstm_cell_training_result_destroy()` | do one training step, and print and free its result |
| `lstm_cell_print()` | prints a cell |

A model's options say what its output is: `LSTM_OUTPUT_NUMBER`, `LSTM_OUTPUT_YES_NO` or
`LSTM_OUTPUT_CLASS`. A new cell gives numbers; set its `output_kind` before the first sequence for
another kind.

### The file of a model

It is one JSON object with these members, and no others:

| Member | What it is |
|---|---|
| `format` | the format's number, now 1 |
| `input_size`, `states_size`, `output_size`, `learning_rate`, `gradient_limit` | the options of the model |
| `output` | what the output is: 0 for numbers, 1 for yes or no, 2 for classes |
| `w_f`, `w_i`, `w_c`, `w_o`, `w_y` | the weights of the forget, input, candidate and output gates, and of the output: lists of rows |
| `b_f`, `b_i`, `b_c`, `b_o`, `b_y` | their biases |

A gate's row has a weight for each input, and then one for each state. Every number has as many digits as
it needs to be read back exactly. A file that isn't a whole model is refused.

### The file of an encoder-decoder

It is one JSON object too, with both models in it:

| Member | What it is |
|---|---|
| `kind` | the text `encoder-decoder` |
| `format` | the format's number, now 1 |
| `encoder`, `decoder` | the two models, each with the members of a model's file |

A file whose two models don't fit each other is refused, with the rule that they break. The two kinds of
file don't mix: `lstm_model_open()` refuses the file of an encoder-decoder, `lstm_pair_open()` that of one
model, and the message names the function that opens it.

### Refusals

A function that refuses its arguments returns 1 or `NULL`, and changes no weight. It logs the reason
through [liblogger](https://github.com/adrian-tech-enthusiast/liblogger), which stays silent until your
program says where the messages go.

## References

- Sepp Hochreiter and Jürgen Schmidhuber, "LSTM can Solve Hard Long Time Lag Problems" (1996).
  <https://proceedings.neurips.cc/paper_files/paper/1996/file/a4d2f0d23dcc84ce983ff9157f8b7f88-Paper.pdf>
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
