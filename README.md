# liblstm

| C | Coverage |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/liblstm/actions/workflows/unit-tests.yml) |

A C library for long short-term memory (LSTM) networks: a model that reads a sequence step by step,
keeps a memory of it, and learns from its mistakes.

## Features

- **A model** that you create, train and ask with three functions. A sequence is a matrix with a row
  for each step. Sequences may have different lengths, and an answer may come at every step or only
  at the end.
- **Training:** the error of each step goes back through all steps before it, so the model learns
  what to remember. One update is one step of gradient descent with as many sequences as you like,
  and a limit for the length of its gradient. The learning rate can change between two updates.
- **Three kinds of output:** numbers with the mean squared error, yes or no with the binary
  cross-entropy, and classes with the cross-entropy.
- **No memory while it trains:** after the longest sequence, an update asks for none.
- **The cell** below the model, with its three gates and the candidate for its memory, for a program
  that wants to see each step.
- **An encoder-decoder:** two models that turn a sequence into another one, which may have another
  length, such as the question `12+30` into its answer `42`.
- **Saving:** a model or an encoder-decoder goes into a JSON file and comes back bit for bit, so
  that its training can go on.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Sepp Hochreiter and Jürgen Schmidhuber, [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (1997) | the cell state that keeps a memory, and its input and output gates | `lstm_cell_forward()` |
| Felix Gers, Jürgen Schmidhuber and Fred Cummins, [Learning to Forget: Continual Prediction with LSTM](https://doi.org/10.1162/089976600300015015) (2000) | the forget gate, which starts open | `lstm_cell_forward()`, `lstm_cell_create()` |
| Xavier Glorot and Yoshua Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010), equation 16 | the range of the first weights | `lstm_cell_create()` |
| Rafal Jozefowicz, Wojciech Zaremba and Ilya Sutskever, [An Empirical Exploration of Recurrent Network Architectures](https://proceedings.mlr.press/v37/jozefowicz15.html) (2015) | the forget gate's first bias of 1 | `lstm_cell_create()` |
| Razvan Pascanu, Tomas Mikolov and Yoshua Bengio, [On the difficulty of training recurrent neural networks](https://proceedings.mlr.press/v28/pascanu13.html) (2013), algorithm 1 | the limit for the length of the gradient | `lstm_model_train()` |
| Ilya Sutskever, Oriol Vinyals and Quoc V. Le, [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) (2014) | the encoder-decoder: one model reads, and another one writes from its last states | `struct lstm_pair` |

What is different from the paper of 1997: the gradient goes back through every step and every gate.
The paper cuts it off at the gates.

## Requirements

You need a C compiler, such as `gcc` or `clang`, and the math library that comes with it. These
libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [3.2.1](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v3.2.1) or later | gives the memory, and lets your program replace where it comes from |
| [liblogger](https://github.com/adrian-tech-enthusiast/liblogger#installation) | [2.0.2](https://github.com/adrian-tech-enthusiast/liblogger/releases/tag/v2.0.2) or later | takes the reason when something is refused |
| [libmatrixmath](https://github.com/adrian-tech-enthusiast/libmatrixmath#installation) | [4.1.1](https://github.com/adrian-tech-enthusiast/libmatrixmath/releases/tag/v4.1.1) or later | has the vectors and matrices, also the ones that your program gives and gets |
| [libstr](https://github.com/adrian-tech-enthusiast/libstr#installation) | [5.6.1](https://github.com/adrian-tech-enthusiast/libstr/releases/tag/v5.6.1) or later | builds the texts of a file |
| [libfile](https://github.com/adrian-tech-enthusiast/libfile#installation) | [3.4.1](https://github.com/adrian-tech-enthusiast/libfile/releases/tag/v3.4.1) or later | reads and writes files |
| [libjson](https://github.com/adrian-tech-enthusiast/libjson#installation) | [5.0.3](https://github.com/adrian-tech-enthusiast/libjson/releases/tag/v5.0.3) or later | reads and writes JSON |
| [libmatrixmath_serializer](https://github.com/adrian-tech-enthusiast/libmatrixmath_serializer#installation) | [4.0.2](https://github.com/adrian-tech-enthusiast/libmatrixmath_serializer/releases/tag/v4.0.2) or later | turns weights into JSON, and JSON into weights |

The build also needs these three, which are only headers. A program that uses liblstm doesn't:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.5.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.5.0) or later | answers small questions about numbers, and has the steps with arrays |
| [libactivation](https://github.com/adrian-tech-enthusiast/libactivation#installation) | [2.0.1](https://github.com/adrian-tech-enthusiast/libactivation/releases/tag/v2.0.1) or later | has the sigmoid, the `tanh()` and the softmax |
| [libloss](https://github.com/adrian-tech-enthusiast/libloss#installation) | [2.1.1](https://github.com/adrian-tech-enthusiast/libloss/releases/tag/v2.1.1) or later | has the loss of each kind of output, and its derivative |

The examples and the tests draw their random numbers with
[libprng](https://github.com/adrian-tech-enthusiast/libprng), and the tests use
[libtest](https://github.com/adrian-tech-enthusiast/libtest). [`.github/deps.txt`](.github/deps.txt)
has the version of each.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/liblstm/releases). After the libraries
above, these commands install version 2.0.2:

1. Download the library and its header:

   ```bash
   VERSION=v2.0.2
   sudo curl -fL https://github.com/adrian-tech-enthusiast/liblstm/releases/download/$VERSION/liblstm.so -o /usr/local/lib/liblstm.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/liblstm/$VERSION/include/lstm.h -o /usr/local/include/lstm.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep liblstm.so
   ```

To put the library into your program instead, take `liblstm.a` from the same release;
[Compiling](#compiling) has the command.

### Building it yourself

This is the shorter way when you have none of the libraries yet. Clone the repository, then build
the library and run its tests:

```bash
git clone https://github.com/adrian-tech-enthusiast/liblstm
cd liblstm
.github/build.sh
```

The build downloads the libraries above by itself, and puts liblstm into `bin/`. To install liblstm
with its header, and then the libraries that it needs, run:

```bash
sudo .github/build.sh install
sudo cp build/deps/unit-tests/lib/*.so /usr/local/lib/
sudo cp build/deps/unit-tests/include/*.h /usr/local/include/
sudo ldconfig
```

For another folder than `/usr/local`, set `PREFIX` for the first command, and copy to the same
place.

## Usage

### Example

This program learns to add. It reads two numbers of 8 bits, one bit of each at a time, the lowest
first, and gives a bit of their sum at each step. It sees only sums and their answers, and has to
find out by itself that it must remember the carry. The random numbers come from
[libprng](https://github.com/adrian-tech-enthusiast/libprng), which liblstm itself doesn't need.

```c
#include <stdio.h>
#include <stdlib.h>
#include <lstm.h>
#include <prng.h>

// Two numbers of 8 bits, a sum of 9, and 500 updates with 16 sums each.
#define STEPS 9
#define SUMS 16
#define UPDATES 500
#define QUESTIONS 4

// The sums for the end. The training never uses them.
static const int questions[QUESTIONS][2] = {{57, 101}, {255, 1}, {86, 170}, {199, 248}};

// The generator of liblstm's weights: a number in [0, 1) from libprng.
static double draw(void *state) {
  return prng_next_double(state);
}

// Draw two numbers that aren't one of the questions.
static void draw_numbers(struct prng *prng, int *a, int *b) {
  int is_question = 1;
  while (is_question != 0) {
    *a = (int)prng_next_below(prng, 256);
    *b = (int)prng_next_below(prng, 256);
    is_question = 0;
    for (int i = 0; i < QUESTIONS; i++) {
      is_question |= *a == questions[i][0] && *b == questions[i][1];
    }
  }
}

// Write a number as a column, one bit in each row, the lowest first.
static void write_bits(struct matrix *matrix, int column, int number) {
  for (int step = 0; step < STEPS; step++) {
    // It refuses only a place outside of the matrix.
    (void)matrix_set(matrix, step, column, (number >> step) & 1);
  }
}

// Ask the model for a sum. Each row of its answer is the probability that the
// bit is 1. A model that failed gives -1.
static int add(struct lstm_model *model, struct matrix *input, int a, int b) {
  write_bits(input, 0, a);
  write_bits(input, 1, b);
  struct matrix *output = lstm_model_predict(model, input);
  int sum = (output == NULL) ? -1 : 0;
  for (int step = 0; output != NULL && step < STEPS; step++) {
    const double *probability = matrix_get(output, step, 0);
    sum += (*probability >= 0.5) ? 1 << step : 0;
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
    int sum = add(model, inputs[0], a, b);
    printf("%d + %d = %d\n", a, b, sum);
  }
  for (int i = 0; i < SUMS; i++) {
    matrix_destroy(inputs[i]);
    matrix_destroy(expected[i]);
  }
  lstm_model_destroy(model);
  prng_destroy(prng);
  return (status == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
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

The seed is fixed, so it prints the same every time. On another machine the last digits of the loss
can differ. It takes 0.2 seconds on one core of an AMD Ryzen AI Max+ 395.

### A question and an answer of another length

A model gives its output while it reads. For `12+30` and the answer ` 42` that is too early: it has
to read the whole question first. A pair does that. Its encoder reads the question, and its decoder
starts from the encoder's last states and writes the answer, one character at a time:

```c
struct lstm_pair *pair = lstm_pair_create(&encoder, &decoder, draw, prng);
int status = lstm_pair_train(pair, questions, answers, BATCH_SIZE, &loss);
struct matrix *answer = lstm_pair_predict(pair, question, ANSWER_LENGTH);
lstm_pair_destroy(pair);
```

[`examples/add_text.c`](examples/add_text.c) is the whole program. It learns from 9,000 of the
10,000 sums of two numbers from 0 to 99, and then answers the other 1,000. With the seed 1 it ends
with:

```text
2+71 =  73
59+17 =  76
29+44 =  73
84+28 = 112
4+67 =  71
988 of 1000 sums that it has never seen are right.
```

Another seed gives other first weights: `./add_text 2` gets 975 right. Each of the seeds 1 to 10
gets from 975 to 996. A run takes about 20 seconds on one core of the same processor.

### Compiling

Save an example as `my_program.c`, and link it with the libraries:

```bash
gcc -o my_program my_program.c -llstm -lmatrixmath_serializer -ljson -lfile -lstr -lmatrixmath -llogger -lprng -lallocator -lm
```

With the static libraries, the program needs none of them when it runs. Each one comes before those
that it calls:

```bash
gcc -o my_program my_program.c liblstm.a libmatrixmath_serializer.a libjson.a libfile.a libstr.a libmatrixmath.a liblogger.a libprng.a liballocator.a -lm
```

Only the examples need libprng. A program that draws its random numbers in another way leaves out
`-lprng` or `libprng.a`.

## API

Each function is described in [`include/lstm.h`](include/lstm.h):

| Function | What it does |
|---|---|
| `lstm_model_create()`, `lstm_model_destroy()` | make a model from its options, and free it |
| `lstm_model_train()` | does one update with some sequences, and gives their mean loss before it |
| `lstm_model_predict()` | gives the output for each step of a sequence |
| `lstm_model_get_options()`, `lstm_model_set_learning_rate()` | give the options of a model, and change how far an update goes |
| `lstm_model_save()`, `lstm_model_open()` | write a model into a file, and make a model of the file |
| `lstm_pair_create()`, `lstm_pair_destroy()` | make an encoder-decoder from the options of its two models, and free it |
| `lstm_pair_train()` | does one update with some questions and their answers, and gives their mean loss before it |
| `lstm_pair_predict()` | gives the answer to a question, as many steps as you ask for |
| `lstm_pair_get_encoder()`, `lstm_pair_get_decoder()` | lend one of the two models, to look at its options or to save it alone |
| `lstm_pair_set_learning_rates()` | changes how far an update goes, for each of the two models |
| `lstm_pair_save()`, `lstm_pair_open()` | write an encoder-decoder into one file, and make an encoder-decoder of the file |
| `lstm_cell_create()`, `lstm_cell_reset()`, `lstm_cell_destroy()` | make a cell from its options, set the states before its first step to zero, and free it |
| `lstm_cell_forward()` | runs a sequence through the cell |
| `lstm_cell_backward()`, `lstm_cell_update_trainable_params()` | compute the gradients, and apply them |
| `lstm_cell_train()`, `lstm_cell_training_result_print()`, `lstm_cell_training_result_destroy()` | do one training step, and print and free its result |
| `lstm_cell_print()` | prints a cell |

The options of a model or a cell say what its output is: `LSTM_OUTPUT_NUMBER`, `LSTM_OUTPUT_YES_NO`
or `LSTM_OUTPUT_CLASS`.

### The file of a model

It is one JSON object with these members, and no others:

| Member | What it is |
|---|---|
| `format` | the format's number, now 1 |
| `input_size`, `states_size`, `output_size`, `learning_rate`, `gradient_limit` | the options of the model |
| `output` | what the output is: 0 for numbers, 1 for yes or no, 2 for classes |
| `w_f`, `w_i`, `w_c`, `w_o`, `w_y` | the weights of the forget gate, the input gate, the candidate, the output gate and the output: lists of rows |
| `b_f`, `b_i`, `b_c`, `b_o`, `b_y` | their biases |

A gate's row has a weight for each input, and then one for each state. Every number has as many
digits as it needs to be read back exactly. A file that isn't a whole model is refused.

### The file of an encoder-decoder

It is one JSON object too, with both models in it:

| Member | What it is |
|---|---|
| `kind` | the text `encoder-decoder` |
| `format` | the format's number, now 1 |
| `encoder`, `decoder` | the two models, each with the members of a model's file |

A file whose two models don't fit each other is refused, with the rule that they break. The two
kinds of file don't mix: `lstm_model_open()` refuses the file of an encoder-decoder,
`lstm_pair_open()` that of one model, and the message names the function that opens it.

### Refusals

A function that refuses its arguments returns 1 or `NULL`, and changes no weight. It logs the reason
through [liblogger](https://github.com/adrian-tech-enthusiast/liblogger), which stays silent until
your program says where the messages go.

## How it is built

Each file of `src/` is one part, and each one calls only those above it:

| File | What it does |
|---|---|
| `lstm_log.c` | hands the reason of a refusal to liblogger |
| `lstm_vectors.c` | creates several vectors together |
| `lstm_output.c` | knows the three kinds of output: how each is shown, what may be expected of it, its loss and its accuracy |
| `lstm_cell_parameters.c` | has the weights and biases of a cell, and its gradient, which has a number for each of them |
| `lstm_cell_step.c` | has the memory of one step: its states, its gates and its output |
| `lstm_cell_workspace.c` | has the memory of the backward pass |
| `lstm_cell.c` | creates a cell of these parts, makes room for the steps of a sequence, and frees it |
| `lstm_cell_forward.c` | does the forward pass: a sequence goes through the cell, from the first step to the last one |
| `lstm_cell_backward.c` | does the backward pass: the error goes back through the steps, from the last one to the first, and gives the gradient |
| `lstm_gradient_limit.c` | makes a gradient shorter that is longer than its limit |
| `lstm_cell_update.c` | moves every weight and bias against its gradient |
| `lstm_update.c` | ends every training: refuses a loss or a gradient that isn't finite, asks for the limit, and changes all cells or none |
| `lstm_cell_train.c` | does one training step of a cell with one sequence |
| `lstm_cell_print.c` | prints a cell |
| `lstm_sequence.c` | reads a matrix as a sequence, with a row for each step: checks it, and runs it through a cell |
| `lstm_model.c` | has the model: a cell that learns from many sequences at once, and predicts |
| `lstm_pair.c` | has the encoder-decoder: two models that learn together |
| `lstm_file.c` | reads the members of a JSON file, and writes a file so that the earlier one stays until the new one is complete |
| `lstm_model_file.c` | saves and opens a model |
| `lstm_pair_file.c` | saves and opens an encoder-decoder |

So a call of `lstm_model_train()` in `lstm_model.c` first lets `lstm_sequence.c` check all sequences
and their expected outputs, and `lstm_cell.c` make room for the longest one. Then, for each
sequence:

1. `lstm_sequence.c` puts the rows of the matrix into the steps of the cell, and
   `lstm_cell_forward.c` runs them: three gates, a candidate, two states and an output for each
   step.
2. `lstm_output.c` compares the outputs with the expected ones. That gives the loss, and the error
   of each step.
3. `lstm_cell_backward.c` takes the errors back through the steps, and adds their part to the
   gradient.

At the end there is one gradient for all sequences, and `lstm_update.c` takes over.
`lstm_gradient_limit.c` makes the gradient shorter when it is too long, and `lstm_cell_update.c`
does the step: it changes all weights, or none when one of them wouldn't be finite.

The formulas of the forward pass stand in the header at `lstm_cell_forward()`, and those of the
backward pass at the top of `lstm_cell_backward.c`.
[The derivation](docs/LSTM-Backpropagation-Through-Time.pdf) shows for one step where they come
from, also [as a picture](docs/LSTM-Backpropagation-Through-Time.svg). It takes half of the squared
error as the loss. The library takes the mean of the squared errors, so its gradient has the factor
2 / `output_size` in addition.

## From version 1 to version 2

A program that uses only the functions of a model or of an encoder-decoder, `lstm_model_...()` and
`lstm_pair_...()`, changes nothing for liblstm itself, and version 2 opens every file of version 1.
But the header takes the vectors and matrices of libmatrixmath 4, so your program needs that version
too, and
[its README](https://github.com/adrian-tech-enthusiast/libmatrixmath#from-version-3-to-version-4)
says what changes there.

**The numbers aren't the same, bit for bit.** The `tanh()` and the losses have more
right digits now, so an output, a loss or a gradient can differ in its last digits. After many
updates these differences grow, so the same seed can give a model with other weights. When you
compare saved numbers bit for bit, write them again.

A program that works with a cell changes three things, and the compiler finds each place.

**A cell gets its options in a struct,** as a model does. It takes the room for its steps itself, so
`units` is gone:

```c
// Version 1
struct lstm_cell *cell = lstm_cell_create(10, 3, 2, 16, 0.1, draw, prng);
cell->output_kind = LSTM_OUTPUT_CLASS;

// Version 2
const struct lstm_cell_options options = {
  .input_size = 3,
  .states_size = 16,
  .output_size = 2,
  .output = LSTM_OUTPUT_CLASS,
  .learning_rate = 0.1,
};
struct lstm_cell *cell = lstm_cell_create(&options, draw, prng);
```

**The weights and biases, and their gradients, are a list of layers:**

| Version 1 | Version 2 |
|---|---|
| `params->w_f`, `params->b_f` | `params->layers[LSTM_FORGET_GATE].weights` and `.bias` |
| `params->w_i`, `params->b_i` | `params->layers[LSTM_INPUT_GATE].weights` and `.bias` |
| `params->w_c`, `params->b_c` | `params->layers[LSTM_CANDIDATE].weights` and `.bias` |
| `params->w_o`, `params->b_o` | `params->layers[LSTM_OUTPUT_GATE].weights` and `.bias` |
| `params->w_y`, `params->b_y` | `params->layers[LSTM_CELL_OUTPUT].weights` and `.bias` |

**The fields of a step say what they hold.** `struct lstm_cell_timestamp` is `struct lstm_cell_step`
now:

| Version 1 | Version 2 |
|---|---|
| `cell->timestamps`, `cell->units` | `cell->steps`, `cell->step_capacity` |
| `in_h`, `in_c` | `hidden_state_before`, `cell_state_before` |
| `out_h`, `out_c` | `hidden_state_after`, `cell_state_after` |
| `cache_x` | `gate_input` |
| `cache_f`, `cache_i`, `cache_c`, `cache_o` | `forget_gate`, `input_gate`, `candidate`, `output_gate` |

The library also refuses some calls that it took before, and the compiler finds none of them:

- **`lstm_cell_backward()` needs a forward pass after each update,** and after a refused
  `lstm_cell_forward()`. Version 1 mixed the steps of the old weights with the new ones.
- **`lstm_cell_backward()` gives `NULL` when the gradient isn't finite,** such as for an expected
  output of 1e308. Version 1 gave infinities.
- **`lstm_cell_update_trainable_params()` refuses a learning rate that is negative,** or that isn't
  a finite number.
- **A new cell, model or encoder-decoder refuses a generator** that gives a number outside of
  `[0, 1)`.
- **A cell or a gradient that is only set to zero is refused,** like a missing one. Version 1
  crashed.

`lstm_cell_print()` has no line for the units any more, because a cell has none.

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
