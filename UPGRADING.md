# Upgrading liblstm

What a program has to change for each new major version of liblstm, with the newest first.

## From version 2 to version 3

Version 3 opens every file of version 2, and the same seed gives a model the same first weights. Its
outputs, its losses and its training have other last digits. What changes most is how your program
calls it, and the compiler finds each of these places. It doesn't find the ones in the next section.

Version 3 needs libmatrixmath 5, libprng 4, libparameter 1 and libdense 5.1, and no liblogger any
more. What changes in a program with matrices is in
[the UPGRADING.md of libmatrixmath](https://github.com/adrian-tech-enthusiast/libmatrixmath/blob/main/UPGRADING.md).

### Look at these yourself

- **The last digits of a result.** The layers come from libdense now. It begins a sum with the bias,
  and version 2 added the bias at the end. So a model that version 2 has saved gives outputs that
  differ by less than 1e-15. A training adds such differences up: after a few steps, the losses
  differed by 5e-13 at most. After hundreds of steps, the same seed can give a model with other
  weights, which is as good on average. When you compare saved numbers bit for bit, write them again.
- **A comparison with 1.** A function that refused a call gave 1 for every reason. Now it says which
  one it was, so `status == 1` finds only some of the refusals. A comparison with 0 is still right,
  because `LSTM_OK` is 0.
- **A `gradient_limit` of 0.** It said that there is no limit, and now `lstm_model_train()` and
  `lstm_pair_train()` refuse it. Write `PARAMETER_NO_LIMIT`. A file with a 0 still has no limit.
- **A learning rate of 0** is taken by `lstm_model_create()` now, for a model that another optimizer
  trains. `lstm_model_train()` refuses it.
- **The same seed gives another encoder-decoder.** The encoder had an output that no answer has ever
  read, and its weights were drawn too. They are gone, so the decoder gets other numbers of the
  generator. A file of version 2 gives the same answers as before, but for their last digits.
- **The accuracy of a model of numbers** counted a number as right within 0.001. Nobody but your
  program knows which distance is near enough, so `right_share` is NaN there.
- **Nothing is logged.** Version 2 wrote the reason of a refusal through liblogger. Now the status
  says it, and `lstm_status_text()` has the sentence. For a file, `struct lstm_error` has the reason
  and its place, and `lstm_error_text()` makes one sentence of both.
- **The text of a model** has the titles `Candidate` and `Output`, in place of `Candidate Gate` and
  `Cell Output`. A learning rate stands there as short as it can be, such as `0.1` or `1e-15`, and
  not with 13 decimals.
- **The numbers in a file are shorter,** such as `0.1` in place of `0.10000000000000001`. They are
  the same numbers, and version 2 can open the file of a model that version 3 wrote. It can't open
  that of an encoder-decoder, which has a new form.

### A model

| Version 2 | Version 3 |
|---|---|
| `#include <lstm.h>` | `#include <lstm_model.h>` |
| `model = lstm_model_create(&options, draw, prng)` | `status = lstm_model_create(&options, draw, prng, &model)` |
| a function of yours that calls `prng_next_double()` | `prng_uniform` of libprng. One of your own stays as it is |
| `lstm_model_train(model, inputs, expected, count, &loss)` | `lstm_model_train(model, examples, count, &loss)` |
| `output = lstm_model_predict(model, input)` | `status = lstm_model_predict(model, input, &output)` |
| `lstm_model_get_options(model)` | `lstm_model_options(model)` |
| `lstm_model_save(model, path)` | `lstm_model_save(model, path, &error)`, or NULL for the error |
| `model = lstm_model_open(path)` | `status = lstm_model_open(path, max_length, &model, &error)`, with `LSTM_NO_LIMIT` for a file of any length |
| `lstm_model_destroy(model)` | `lstm_model_destroy(&model)`, which sets your pointer to NULL |
| `int` for a size in the options | `size_t` |

The two lists of matrices are one list of examples, so a question can't get the answer of another
one:

```c
// Version 2
struct matrix *inputs[2] = {first_input, second_input};
struct matrix *expected[2] = {first_expected, second_expected};
int status = lstm_model_train(model, inputs, expected, 2, &loss);

// Version 3
const struct lstm_example examples[] = {
  {.input = first_input, .expected = first_expected},
  {.input = second_input, .expected = second_expected},
};
enum lstm_status status = lstm_model_train(model, examples, 2, &loss);
```

### An encoder-decoder

It has one set of options. So its two halves always fit each other:

```c
// Version 2
const struct lstm_model_options encoder = {
  .input_size = 12, .states_size = 32, .output_size = 1, .output = LSTM_OUTPUT_NUMBER,
  .learning_rate = 2.0, .gradient_limit = 1.0,
};
const struct lstm_model_options decoder = {
  .input_size = 12, .states_size = 32, .output_size = 12, .output = LSTM_OUTPUT_CLASS,
  .learning_rate = 2.0, .gradient_limit = 1.0,
};
struct lstm_pair *pair = lstm_pair_create(&encoder, &decoder, draw, prng);

// Version 3
const struct lstm_pair_options options = {
  .input_size = 12,
  .states_size = 32,
  .class_count = 12,
  .learning_rates = {.encoder = 2.0, .decoder = 2.0},
  .gradient_limit = 1.0,
};
struct lstm_pair *pair = NULL;
enum lstm_status status = lstm_pair_create(&options, prng_uniform, &prng, &pair);
```

| Version 2 | Version 3 |
|---|---|
| `#include <lstm.h>` | `#include <lstm_pair.h>` |
| `lstm_pair_train(pair, inputs, expected, count, &loss)` | `lstm_pair_train(pair, examples, count, &loss)` |
| `answer = lstm_pair_predict(pair, input, step_count)` | `status = lstm_pair_predict(pair, step_count, input, &answer)` |
| `lstm_pair_set_learning_rates(pair, 0.1, 0.2)` | `lstm_pair_set_learning_rates(pair, &(struct lstm_pair_rates){.encoder = 0.1, .decoder = 0.2})` |
| `lstm_pair_get_encoder(pair)`, `lstm_pair_get_decoder(pair)` for the options | `lstm_pair_options(pair)` |
| the same two for the weights | `lstm_pair_list_parameters(pair, blocks, 18)` |
| the same two to save one half as a model | nothing: a half alone answers no question |
| `lstm_pair_save()`, `lstm_pair_open()`, `lstm_pair_destroy()` | the same changes as for a model |

### A cell

A cell has only its gates and its states now. An output, its loss and a training are what makes it a
model, so a program that used a cell for these takes a model. The fields of its structs can't be
reached any more, and functions take their place:

| Version 2 | Version 3 |
|---|---|
| `#include <lstm.h>` | `#include <lstm_cell.h>` |
| `cell = lstm_cell_create(&options, draw, prng)` | `status = lstm_cell_create(&shape, draw, prng, &cell)`, with the two sizes in the shape |
| `lstm_cell_forward(cell, inputs, step_count)`, with a vector for each step | `lstm_cell_forward(cell, &pass)`, with a matrix in `.input` |
| `lstm_cell_reset(cell)` | nothing: a sequence starts without a memory, when `.first_states` is NULL |
| `cell->steps[0]->hidden_state_before`, `->cell_state_before` to set them | `.first_states` of the pass |
| the states after the last step | `.last_states` of the pass |
| `cell->steps[i]->hidden_state_after` of all steps | `.hidden_states` of the pass |
| `cell->steps[i]->forget_gate`, and the others | `lstm_cell_view_step(cell, LSTM_STEP_FORGET_GATE, i)`, and the others |
| `cell->steps[i]->output`, `->raw_output` | `lstm_model_predict()` of a model |
| `gradients = lstm_cell_backward(cell, outputs)` | `lstm_cell_backward(cell, &pass)`, with the gradient by each hidden state in `.d_hidden_states`. For a loss, take `lstm_model_compute_gradient()` |
| `cell->params`, `cell->gradients` | `lstm_cell_list_parameters(cell, blocks, 8)` |
| `lstm_cell_update_trainable_params(cell, gradients)` | a step of your optimizer with that list |
| `lstm_cell_train(cell, inputs, outputs, step_count)` | `lstm_model_train()` of a model |
| `.loss`, `.accuracy` of its result | `lstm_model_measure()`, which gives `.loss` and `.right_share` |
| `.perplexity` of its result | `exp(measure.loss)` |
| `lstm_cell_print(cell)` | `lstm_cell_write_text(cell, stdout)`, or `lstm_model_write_text(model, stdout)`, whose first line is `LSTM Model:` |

## From version 1 to version 2

A program that uses only the functions of a model or of an encoder-decoder, `lstm_model_...()` and
`lstm_pair_...()`, changes nothing for liblstm itself, and version 2 opens every file of version 1.
But the header takes the vectors and matrices of libmatrixmath 4, so your program needs that version
too, and
[its UPGRADING.md](https://github.com/adrian-tech-enthusiast/libmatrixmath/blob/main/UPGRADING.md#from-version-3-to-version-4)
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
