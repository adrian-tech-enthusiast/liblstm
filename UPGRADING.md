# Upgrading liblstm

What a program has to change for each new major version of liblstm, with the newest first.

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
