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
- **Any other optimizer:** the library also gives the gradient alone, and a list of all weights and
  biases. So libtraining can train a model with AdamW, and keep the weights of its best epoch.
- **Three kinds of output:** numbers with the mean squared error, yes or no with the binary
  cross-entropy, and classes with the cross-entropy.
- **A measure** for sequences that the training never sees: the loss, and the share of right
  answers.
- **No memory while it trains:** after the longest sequence, an update asks for none.
- **An encoder-decoder:** a pair of cells that turns a sequence into another one, which may have
  another length, such as the question `12+30` into its answer `42`.
- **The cell** alone, with its states and its gates, for a program that builds something new, such
  as several cells one above the other.
- **Saving:** a model or an encoder-decoder goes into a JSON file and comes back bit for bit, so
  that its training can go on.
- **A reason for every refusal:** each function says with a status what was wrong, and a refusal
  changes no weight.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Sepp Hochreiter and Jürgen Schmidhuber, [Long Short-Term Memory](https://doi.org/10.1162/neco.1997.9.8.1735) (1997) | the cell state that keeps a memory, and its input and output gates | `lstm_cell_forward()` |
| Felix Gers, Jürgen Schmidhuber and Fred Cummins, [Learning to Forget: Continual Prediction with LSTM](https://doi.org/10.1162/089976600300015015) (2000) | the forget gate, which starts open | `lstm_cell_forward()`, `lstm_cell_create()` |
| Xavier Glorot and Yoshua Bengio, [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) (2010), equation 16 | the range of the first weights | `lstm_cell_create()` |
| Rafal Jozefowicz, Wojciech Zaremba and Ilya Sutskever, [An Empirical Exploration of Recurrent Network Architectures](https://proceedings.mlr.press/v37/jozefowicz15.html) (2015) | the forget gate's first bias of 1 | `lstm_cell_create()` |
| Razvan Pascanu, Tomas Mikolov and Yoshua Bengio, [On the difficulty of training recurrent neural networks](https://proceedings.mlr.press/v28/pascanu13.html) (2013), algorithm 1 | the limit for the length of the gradient | `lstm_model_train()` |
| Ilya Sutskever, Oriol Vinyals and Quoc V. Le, [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) (2014) | the encoder-decoder: one cell reads, and another one writes from its last states | `struct lstm_pair` |

What is different from the paper of 1997: the gradient goes back through every step and every gate.
The paper cuts it off at the gates.

## Requirements

You need a C compiler, such as `gcc` or `clang`, and the math library that comes with it. These
libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.2.2](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.2.2) or later | gives the memory, and lets your program replace where it comes from |
| [libprng](https://github.com/adrian-tech-enthusiast/libprng#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/libprng/releases/tag/v4.0.0) or later | draws the first weights from the generator of your program |
| [libmatrixmath](https://github.com/adrian-tech-enthusiast/libmatrixmath#installation) | [5.1.1](https://github.com/adrian-tech-enthusiast/libmatrixmath/releases/tag/v5.1.1) or later | has the vectors and matrices that your program gives and gets |
| [libparameter](https://github.com/adrian-tech-enthusiast/libparameter#installation) | [1.0.1](https://github.com/adrian-tech-enthusiast/libparameter/releases/tag/v1.0.1) or later | has the list of the weights and biases, and limits the gradient |
| [libdense](https://github.com/adrian-tech-enthusiast/libdense#installation) | [5.1.1](https://github.com/adrian-tech-enthusiast/libdense/releases/tag/v5.1.1) or later | has the layers of a cell and of a model, and their gradients |
| [libstr](https://github.com/adrian-tech-enthusiast/libstr#installation) | [6.5.1](https://github.com/adrian-tech-enthusiast/libstr/releases/tag/v6.5.1) or later | writes texts and numbers, here and for libjson |
| [libfile](https://github.com/adrian-tech-enthusiast/libfile#installation) | [4.3.1](https://github.com/adrian-tech-enthusiast/libfile/releases/tag/v4.3.1) or later | reads and writes files for libjson |
| [libjson](https://github.com/adrian-tech-enthusiast/libjson#installation) | [6.4.1](https://github.com/adrian-tech-enthusiast/libjson/releases/tag/v6.4.1) or later | reads and writes JSON |
| [libmatrixmath_serializer](https://github.com/adrian-tech-enthusiast/libmatrixmath_serializer#installation) | [5.0.2](https://github.com/adrian-tech-enthusiast/libmatrixmath_serializer/releases/tag/v5.0.2) or later | turns weights into JSON, and JSON into weights |

The build also needs these four, which are only headers. `.github/build.sh` fetches them. A program
that uses liblstm doesn't need them:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.2.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.2.0) or later | answers small questions about numbers, and has the steps with arrays |
| [libutf8](https://github.com/adrian-tech-enthusiast/libutf8#installation) | [1.1.0](https://github.com/adrian-tech-enthusiast/libutf8/releases/tag/v1.1.0) or later | looks at characters for libstr and libjson |
| [libactivation](https://github.com/adrian-tech-enthusiast/libactivation#installation) | [4.0.1](https://github.com/adrian-tech-enthusiast/libactivation/releases/tag/v4.0.1) or later | has the sigmoid, the `tanh()` and the softmax |
| [libloss](https://github.com/adrian-tech-enthusiast/libloss#installation) | [3.0.0](https://github.com/adrian-tech-enthusiast/libloss/releases/tag/v3.0.0) or later | has the loss of each kind of output, and its derivative |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest) and
[libgradientcheck](https://github.com/adrian-tech-enthusiast/libgradientcheck). One example needs
[libtraining](https://github.com/adrian-tech-enthusiast/libtraining),
[libadamw](https://github.com/adrian-tech-enthusiast/libadamw) and
[libdataset](https://github.com/adrian-tech-enthusiast/libdataset). `.github/build.sh` fetches all
five.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/liblstm/releases). After the libraries
above, these commands install version 3.0.1:

1. Download the library and its six headers:

   ```bash
   VERSION=v3.0.1
   sudo curl -fL https://github.com/adrian-tech-enthusiast/liblstm/releases/download/$VERSION/liblstm.so.3 -o /usr/local/lib/liblstm.so.3
   sudo ln -sf liblstm.so.3 /usr/local/lib/liblstm.so
   for header in lstm_cell lstm_classes lstm_example lstm_model lstm_pair lstm_status_codes; do
     sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/liblstm/$VERSION/include/$header.h -o /usr/local/include/$header.h
   done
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
with its headers, and then the libraries that it needs, run:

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
[libprng](https://github.com/adrian-tech-enthusiast/libprng).

```c
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <lstm_model.h>
#include <prng.h>

// Two numbers of 8 bits, a sum of 9, and 500 updates with 16 sums each.
#define STEPS 9
#define SUMS 16
#define UPDATES 500
#define QUESTIONS 4

// The sums for the end. The training never uses them.
static const int questions[QUESTIONS][2] = {{57, 101}, {255, 1}, {86, 170}, {199, 248}};

// A sum as the model reads it: two matrices over the numbers of this struct.
struct sum {
  double bits[STEPS][2];
  double right_bits[STEPS][1];
  struct matrix input;
  struct matrix expected;
};

// Write a + b: a row for each step with a bit of both numbers, the lowest first,
// and a row with the bit of their sum.
static void write_sum(int a, int b, struct sum *sum_out) {
  for (int step = 0; step < STEPS; step++) {
    sum_out->bits[step][0] = (a >> step) & 1;
    sum_out->bits[step][1] = (b >> step) & 1;
    sum_out->right_bits[step][0] = ((a + b) >> step) & 1;
  }
  sum_out->input = (struct matrix){
    .items = sum_out->bits[0], .row_count = STEPS, .column_count = 2};
  sum_out->expected = (struct matrix){
    .items = sum_out->right_bits[0], .row_count = STEPS, .column_count = 1};
}

// Draw two numbers that aren't one of the questions.
static void draw_numbers(struct prng *prng, int *a_out, int *b_out) {
  bool is_question = true;
  while (is_question) {
    *a_out = (int)prng_next_below(prng, 256);
    *b_out = (int)prng_next_below(prng, 256);
    is_question = false;
    for (int i = 0; i < QUESTIONS; i++) {
      is_question = is_question || (*a_out == questions[i][0] && *b_out == questions[i][1]);
    }
  }
}

// Do one update with new sums.
static enum lstm_status train_once(struct lstm_model *model, struct prng *prng, double *loss_out) {
  struct sum sums[SUMS];
  struct lstm_example examples[SUMS];
  for (int i = 0; i < SUMS; i++) {
    int a = 0;
    int b = 0;
    draw_numbers(prng, &a, &b);
    write_sum(a, b, &sums[i]);
    examples[i].input = &sums[i].input;
    examples[i].expected = &sums[i].expected;
  }
  return lstm_model_train(model, examples, SUMS, loss_out);
}

// Ask the model for a sum, and print it. Each row of its answer is the
// probability that the bit is 1.
static enum lstm_status ask(struct lstm_model *model, int a, int b) {
  struct sum sum;
  struct matrix *output = NULL;
  write_sum(a, b, &sum);
  enum lstm_status status = lstm_model_predict(model, &sum.input, &output);
  if (status != LSTM_OK) {
    return status;
  }
  int answer = 0;
  for (int step = 0; step < STEPS; step++) {
    answer += (output->items[step] >= 0.5) ? 1 << step : 0;
  }
  matrix_destroy(&output);
  printf("%d + %d = %d\n", a, b, answer);
  return LSTM_OK;
}

int main(void) {
  // Each step reads a bit of both numbers and gives a bit of the sum. The model
  // has to find out by itself that it must remember the carry.
  const struct lstm_model_options options = {
    .input_size = 2,
    .states_size = 16,
    .output_size = 1,
    .output = LSTM_OUTPUT_YES_NO,
    .learning_rate = 4.0,
    .gradient_limit = 1.0,
  };
  struct prng prng = prng_start(1);
  struct lstm_model *model = NULL;
  enum lstm_status status = lstm_model_create(&options, prng_uniform, &prng, &model);

  // Train it.
  for (int update = 1; update <= UPDATES && status == LSTM_OK; update++) {
    double loss = 0.0;
    status = train_once(model, &prng, &loss);
    if (status == LSTM_OK && (update == 1 || update % 100 == 0)) {
      printf("update %3d: loss %.4f\n", update, loss);
    }
  }

  // Ask it for sums that it has never seen.
  for (int i = 0; i < QUESTIONS && status == LSTM_OK; i++) {
    status = ask(model, questions[i][0], questions[i][1]);
  }
  lstm_model_destroy(&model);
  if (status != LSTM_OK) {
    const char *reason = lstm_status_text(status);
    fprintf(stderr, "%s\n", reason);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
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

### The whole way, from texts to a prediction

[`examples/read_numbers.c`](examples/read_numbers.c) trains a model that reads a number in words,
and writes its digits. With the seed 1, it prints:

```text
epoch  1: loss 1.8056,  39.5 % of the digits are right
epoch 10: loss 0.1221,  96.5 % of the digits are right
epoch 20: loss 0.0212,  99.7 % of the digits are right
epoch 30: loss 0.0130,  99.8 % of the digits are right
epoch 40: loss 0.0079,  99.8 % of the digits are right
epoch 50: loss 0.0075,  99.7 % of the digits are right
epoch 60: loss 0.0068,  99.7 % of the digits are right
The model keeps the weights of epoch 57, with the loss 0.0068.
    one hundred sixty-three... 163
   eight hundred forty-four... 844
  five hundred twenty-eight... 528
              eight hundred... 800
  seven hundred ninety-five... 795
197 of 200 numbers that it has never seen are right.
```

It learns from 600 of the numbers from 0 to 999. Another 200 say after each epoch how good the model
is, and the last 200 are the test. The model reads one character after the other, and gives a digit
at each of the three dots. So it has to remember the whole number until then.

Three libraries do the work around the model:

```c
// libdataset turns a text into a matrix, with a row for each character.
enum dataset_status text_status = dataset_encode_text("forty-two...", LETTERS, &words);

// libtraining asks for the gradient of each example, and for the loss after each epoch. It steps
// with AdamW of libadamw, and ends with the weights of the best epoch.
enum training_status training_status = training_create(blocks, block_count, &settings, &examples, &training);
training_status = training_run(training, NULL);

// The output of the model becomes a text again. Its last three characters are the digits.
enum lstm_status status = lstm_model_predict(model, words, &output);
text_status = dataset_decode_text(output, DIGITS, &answer);
```

- **Each of the seeds 1 to 48 gets from 194 to 200 right,** and 198 in the middle.
- **The best epoch matters.** The loss of a training can jump shortly before the end. With the
  weights of the last epoch, one of these 48 models gets only 108 right.
- **A run takes about 10 seconds** on one core of the same processor.

### A question and an answer of another length

A model gives its output while it reads. For `12+30` and the answer ` 42` that is too early: it has
to read the whole question first. A pair does that. Its encoder reads the question, and its decoder
starts from the encoder's last states and writes the answer, one character at a time:

```c
struct lstm_pair *pair = NULL;
struct matrix *answer = NULL;
enum lstm_status status = lstm_pair_create(&options, prng_uniform, &prng, &pair);
status = lstm_pair_train(pair, examples, BATCH_SIZE, &loss);
status = lstm_pair_predict(pair, ANSWER_LENGTH, question, &answer);
matrix_destroy(&answer);
lstm_pair_destroy(&pair);
```

[`examples/add_text.c`](examples/add_text.c) is the whole program. It learns from 9,000 of the
10,000 sums of two numbers from 0 to 99, and then answers the other 1,000. With the seed 1 it ends
with:

```text
57+44 = 101
0+34 =  34
72+8 =  80
16+21 =  37
38+31 =  69
995 of 1000 sums that it has never seen are right.
```

Another seed gives other first weights: `./add_text 2` gets 997 right. Nine of the seeds 1 to 10 get
from 991 to 997. The seed 9 gets 951, because the loss goes up again shortly before the end, and
this training keeps the last weights and not the best ones. A run takes about 16 seconds on one core
of the same processor.

### Characters, words and other classes

A model of classes reads and gives a row of numbers for each step, and a program has classes as
numbers from 0 on. [`lstm_classes.h`](include/lstm_classes.h) converts both ways:

```c
// Three steps with the classes 2, 0 and 1 of 4: a row for each, with a 1 in its column.
const size_t classes[] = {2, 0, 1};
struct matrix *input = NULL;
enum lstm_status status = lstm_classes_to_matrix(4, classes, 3, &input);

// The likeliest class of each step of an output.
size_t answers[3];
status = lstm_matrix_to_classes(output, answers, 3);
```

### How good a model is

`lstm_model_measure()` and `lstm_pair_measure()` give the loss and the share of right answers, and
change no weight. Keep some sequences out of the training and measure those: a model can know its
own sequences by heart.

```c
struct lstm_measure measure;
enum lstm_status status = lstm_model_measure(model, kept_out, kept_out_count, &measure);
if (status == LSTM_OK) {
  printf("loss %.3f, %.1f %% right\n", measure.loss, 100.0 * measure.right_share);
}
```

For a model of numbers the share is NaN. Whether a number is near enough, only your program knows.

### Another optimizer

`lstm_model_train()` takes plain steps of gradient descent. For another way to learn, such as AdamW,
take the gradient of an example and the list of the weights:

```c
struct parameter_block blocks[10];
size_t block_count = lstm_model_list_parameters(model, blocks, 10);
enum lstm_status status = lstm_model_compute_gradient(model, &example, &loss);
```

Each block has the values, their gradient, a name such as `cell, forget gate, weight`, and whether a
weight decay may make them smaller. It is the list of
[libparameter](https://github.com/adrian-tech-enthusiast/libparameter), which other optimizers read
too. A pair has `lstm_pair_list_parameters()` and `lstm_pair_compute_gradient()`.

[libtraining](https://github.com/adrian-tech-enthusiast/libtraining) has the whole loop: the order
of the examples, the steps of AdamW, when to stop, and the weights of the best epoch.
[`examples/read_numbers.c`](examples/read_numbers.c) uses it.

### Your own layers

`lstm_cell_forward()` sends a sequence through a cell and gives the hidden state after each step. So
the hidden states of one cell can be the input of the next one:

```c
struct lstm_forward_pass lower_pass = {.input = input, .hidden_states = hidden_states};
struct lstm_forward_pass upper_pass = {.input = hidden_states, .hidden_states = outputs};
enum lstm_status status = lstm_cell_forward(lower, &lower_pass);
status = lstm_cell_forward(upper, &upper_pass);
```

On the way back, the `.d_input` that `lstm_cell_backward()` gives for the upper cell is the
`.d_hidden_states` of the lower one.

A long sequence can go through in pieces. Give the same states as `.first_states` and as
`.last_states`, and each piece starts from where the one before it ended.

### Compiling

Save an example as `my_program.c`, and link it with the library. The examples also call
libmatrixmath and libprng themselves, so they name them too:

```bash
gcc -o my_program my_program.c -llstm -lmatrixmath -lprng
```

With the static libraries, the program needs none of them when it runs. Each one comes before those
that it calls:

```bash
gcc -o my_program my_program.c liblstm.a libdense.a libparameter.a libmatrixmath_serializer.a libjson.a libfile.a libstr.a libmatrixmath.a libprng.a liballocator.a -lm
```

## API

Each function is described in its header. [`include/lstm_model.h`](include/lstm_model.h) has the
model:

| Function | What it does |
|---|---|
| `lstm_model_create()`, `lstm_model_destroy()` | make a model from its options, and free it |
| `lstm_model_train()` | does one update with some sequences, and gives their mean loss before it |
| `lstm_model_measure()` | gives the mean loss of some sequences and the share of right answers |
| `lstm_model_predict()` | gives the output for each step of a sequence |
| `lstm_model_options()`, `lstm_model_set_learning_rate()` | give the options of a model, and change how far an update goes |
| `lstm_model_list_parameters()`, `lstm_model_compute_gradient()` | list the weights and biases, and compute the gradient of one sequence, for another optimizer |
| `lstm_model_save()`, `lstm_model_open()` | write a model into a file, and make a model of the file |
| `lstm_model_write_text()` | writes a model as text, for a reader |

The options of a model say what its output is: `LSTM_OUTPUT_NUMBER`, `LSTM_OUTPUT_YES_NO` or
`LSTM_OUTPUT_CLASS`.

[`include/lstm_pair.h`](include/lstm_pair.h) has the encoder-decoder:

| Function | What it does |
|---|---|
| `lstm_pair_create()`, `lstm_pair_destroy()` | make a pair from its options, and free it |
| `lstm_pair_train()` | does one update with some questions and their answers, and gives their mean loss before it |
| `lstm_pair_measure()` | gives the mean loss of some questions and the share of right classes |
| `lstm_pair_predict()` | gives the answer to a question, as many steps as you ask for |
| `lstm_pair_options()`, `lstm_pair_set_learning_rates()` | give the options of a pair, and change how far an update goes, for each of the two cells |
| `lstm_pair_list_parameters()`, `lstm_pair_compute_gradient()` | do the same as the two of a model |
| `lstm_pair_save()`, `lstm_pair_open()` | write a pair into one file, and make a pair of the file |
| `lstm_pair_write_text()` | writes a pair as text, for a reader |

[`include/lstm_cell.h`](include/lstm_cell.h) has the cell, which a model and a pair are built with:

| Function | What it does |
|---|---|
| `lstm_cell_create()`, `lstm_cell_destroy()` | make a cell from its two sizes, and free it |
| `lstm_cell_shape()` | gives the two sizes |
| `lstm_cell_forward()` | sends a sequence through the cell |
| `lstm_cell_backward()` | sends the gradient of the loss back through it |
| `lstm_cell_list_parameters()` | lists the weights and biases, each with its gradient |
| `lstm_cell_view_step()` | shows a gate, the candidate or a state at one step |
| `lstm_cell_write_text()` | writes a cell as text, for a reader |

The other three headers are small, and two of them come with the ones above:

| Header | What it has |
|---|---|
| [`include/lstm_example.h`](include/lstm_example.h) | `struct lstm_example`, a sequence with its right answer, and `struct lstm_measure` |
| [`include/lstm_status_codes.h`](include/lstm_status_codes.h) | `enum lstm_status` with `lstm_status_text()`, which gives the sentence for a status, and `struct lstm_error` with `lstm_error_text()`, which writes the one for a file |
| [`include/lstm_classes.h`](include/lstm_classes.h) | `lstm_classes_to_matrix()` and `lstm_matrix_to_classes()` |

### Refusals

Every function that can fail gives an `enum lstm_status`:

| Status | What was wrong |
|---|---|
| `LSTM_OK` | nothing: it worked, and it is 0 |
| `LSTM_BAD_ARGUMENT` | the call: something is missing, an option is out of its range, or a matrix has the wrong size |
| `LSTM_NO_MEMORY` | there is not enough memory |
| `LSTM_NOT_FINITE` | a number that your program gave is NaN or infinite |
| `LSTM_NO_PROBABILITY` | an expected output is no probability, or the classes of a step don't add up to 1 |
| `LSTM_RESULT_NOT_FINITE` | the numbers of your program are right, and a result isn't finite: the weights have become too large, and a lower learning rate can help |
| `LSTM_TOO_LARGE` | a count or a size is too large for any array, such as one that went below 0, or a file is above your limit |
| `LSTM_WRONG_FORM` | a file isn't the file of a whole model, or of a whole pair |
| `LSTM_READ_FAILED`, `LSTM_WRITE_FAILED` | the system refused to read or to write. An earlier file is as it was |
| `LSTM_NAME_NOT_SYNCED` | a file is saved, and only its name may not be on the disk yet |
| `LSTM_CALLBACK_FAILED` | your generator gave a number that isn't in [0, 1) |

After a refusal every weight is as it was, and so is each place for a result, but for a pointer to
a new object: it is NULL.

A function that opens or saves a file also fills a `struct lstm_error`, when it gets one. It has the
reason, the line and the column in the file, and the number that the system gave.
`lstm_error_text()` makes one sentence of it, with the place in front when there is one:

```c
struct lstm_error error;
enum lstm_status status = lstm_model_open("model.json", 1000000, &model, &error);
if (status != LSTM_OK) {
  char sentence[LSTM_ERROR_TEXT_SIZE];
  lstm_error_text(&error, sentence);
  fprintf(stderr, "model.json: %s\n", sentence);
}
```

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

It is one JSON object too:

| Member | What it is |
|---|---|
| `kind` | the text `encoder-decoder` |
| `format` | the format's number, now 2 |
| `input_size`, `states_size`, `class_count`, `encoder_learning_rate`, `decoder_learning_rate`, `gradient_limit` | the options of the pair |
| `encoder` | an object with the weights and biases of the four gates, such as `w_f` and `b_f` |
| `decoder` | the same, and `w_y` and `b_y` for its output |

Version 2 of the library wrote the format 1, with two whole models in it. `lstm_pair_open()` opens
it too, and leaves the encoder's output out, which no answer has ever read.

In both kinds of file, a `gradient_limit` of 0 stands for no limit. The two kinds don't mix:
`lstm_model_open()` refuses the file of an encoder-decoder, and `lstm_pair_open()` that of one
model.

## How it is built

Each file of `src/` is one part, and each one calls only those above it:

| File | What it does |
|---|---|
| `status_codes.c` | has the sentence of each status, and writes the one of an error |
| `check.c` | answers questions about the matrices and the vectors of a program |
| `layer.c` | hands rows to the dense layers of libdense, forward and back. It finds a single gate in the one dense layer that a cell has, and draws the first weights |
| `cell.c` | creates a cell, whose four layers are one dense layer, makes room for the steps of a sequence, and frees it |
| `cell_forward.c` | sends a sequence through a cell, from the first step to the last one |
| `cell_backward.c` | sends the gradient back through the steps, from the last one to the first |
| `output.c` | knows the three kinds of output: how each is shown, what may be expected of it, its loss, and which answers are right |
| `classes.c` | turns classes into a matrix, and a matrix into the likeliest classes |
| `examples.c` | checks the sequences and the answers of a training |
| `update.c` | ends every simple training: refuses a loss or a gradient that isn't finite, asks for the limit, and moves every weight against its gradient |
| `model.c` | creates a model of a cell and an output layer, lists its weights, and frees it |
| `model_run.c` | sends one sequence through a model, compares its outputs, and sends the gradient back |
| `model_train.c` | trains a model with many sequences, and measures it |
| `pair.c` | creates an encoder-decoder of a cell and a model, lists its weights, and frees it |
| `pair_train.c` | trains a pair, measures it, and asks it |
| `text.c` | writes a cell, a model and a pair as text |
| `file.c` | opens and saves a JSON file, and says why one is refused |
| `file_weights.c` | reads and writes the weights and biases of a layer |
| `model_file.c` | saves and opens a model |
| `pair_file.c` | saves and opens an encoder-decoder |

So a call of `lstm_model_train()` in `model_train.c` first lets `examples.c` check all sequences and
their expected outputs. Then, for each sequence:

1. `cell_forward.c` runs its steps: three gates, a candidate and two states for each. The output
   layer turns the hidden state of a step into its output.
2. `output.c` compares the outputs with the expected ones. That gives the loss, and the gradient of
   each output.
3. `cell_backward.c` takes the gradients back through the steps, and adds their part to the gradient
   of every weight.

At the end there is one gradient for all sequences, and `update.c` takes over. It makes the gradient
shorter when it is too long, and then it changes all weights, or none when one of them wouldn't be
finite.

The formulas of the forward pass stand at the top of
[`include/lstm_cell.h`](include/lstm_cell.h), and those of the backward pass at the top of
`cell_backward.c`. [The derivation](docs/LSTM-Backpropagation-Through-Time.pdf) shows for one step
where they come from, also [as a picture](docs/LSTM-Backpropagation-Through-Time.svg). It takes half
of the squared error as the loss. The library takes the mean of the squared errors, so its gradient
has the factor 2 / `output_size` in addition.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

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

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 2.3.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> liblstm by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/liblstm

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
