#include <limits.h>
#include <math.h>
#include <allocator.h>
#include "../include/lstm.h"
#include "lstm_cell.h"
#include "lstm_cell_compute.h"
#include "lstm_cell_parameters.h"
#include "lstm_cell_step.h"
#include "lstm_cell_training_result.h"
#include "lstm_log.h"
#include "lstm_output.h"

/**
 * Tell whether a cell can have these sizes.
 *
 * @param int units
 *   For how many steps the cell makes room.
 * @param int input_size
 *   How many numbers one step reads.
 * @param int output_size
 *   How many numbers one step gives.
 * @param int states_size
 *   How many numbers each of the two states has.
 *
 * @return int
 *   1 when each is at least 1, and a gate's columns, input_size + states_size, fit into an int;
 *   otherwise 0.
 */
static int are_sizes_right(int units, int input_size, int output_size, int states_size) {
  if (units < 1 || output_size < 1) {
    return 0;
  }
  if (input_size < 1 || states_size < 1 || input_size > INT_MAX - states_size) {
    return 0;
  }
  return 1;
}

/** {@inheritdoc} */
struct lstm_cell *lstm_internal_cell_create_zeros(int units, int input_size, int output_size, int states_size, double learning_rate) {
  if (are_sizes_right(units, input_size, output_size, states_size) == 0) {
    lstm_internal_log_refusal("A cell's sizes must be at least 1, and input_size + states_size must fit into an int.");
    return NULL;
  }
  if (!isfinite(learning_rate) || learning_rate < 0.0) {
    lstm_internal_log_refusal("A cell's learning rate must be a finite number that isn't negative.");
    return NULL;
  }
  struct lstm_cell *cell = allocator_allocate(1, sizeof *cell);
  if (cell == NULL) {
    lstm_internal_log_refusal("There is no memory for a cell.");
    return NULL;
  }

  // The sizes and the settings. The parts below need the sizes.
  cell->units = 0;
  cell->step_count = 0;
  cell->input_size = input_size;
  cell->output_size = output_size;
  cell->states_size = states_size;
  cell->output_kind = LSTM_OUTPUT_NUMBER;
  cell->learning_rate = learning_rate;
  cell->timestamps = NULL;

  // The weights, their gradient, and what the backward pass works in.
  cell->params = lstm_internal_parameters_create(cell);
  cell->gradients = lstm_internal_parameters_create(cell);
  cell->workspace = lstm_internal_workspace_create(cell);
  if (cell->params == NULL || cell->gradients == NULL || cell->workspace == NULL) {
    lstm_internal_log_refusal("There is no memory for a cell's weights.");
    lstm_cell_destroy(cell);
    return NULL;
  }

  // The first steps.
  if (lstm_internal_cell_reserve_steps(cell, units) != 0) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  return cell;
}

/** {@inheritdoc} */
struct lstm_cell *lstm_cell_create(int units, int input_size, int output_size, int states_size, double learning_rate, vector_uniform_function uniform, void *state) {
  if (uniform == NULL) {
    lstm_internal_log_refusal("A new cell needs a generator for its weights.");
    return NULL;
  }
  struct lstm_cell *cell = lstm_internal_cell_create_zeros(units, input_size, output_size, states_size, learning_rate);
  if (cell == NULL) {
    return NULL;
  }
  lstm_internal_parameters_draw(cell->params, uniform, state);
  return cell;
}

/** {@inheritdoc} */
void lstm_cell_destroy(struct lstm_cell *cell) {
  if (cell == NULL) {
    return;
  }

  // The steps that were created, then the list of them.
  for (int i = 0; i < cell->units; i++) {
    lstm_internal_cell_step_destroy(cell->timestamps[i]);
  }
  allocator_free(cell->timestamps);

  // The weights and the workspace, then the cell itself.
  lstm_internal_parameters_destroy(cell->params);
  lstm_internal_parameters_destroy(cell->gradients);
  lstm_internal_workspace_destroy(cell->workspace);
  allocator_free(cell);
}

/** {@inheritdoc} */
int lstm_internal_cell_reserve_steps(struct lstm_cell *cell, int step_count) {
  if (step_count <= cell->units) {
    return 0;
  }

  // The list first. When it fails, the old one is still there.
  struct lstm_cell_timestamp **timestamps = allocator_resize(cell->timestamps, (size_t)step_count, sizeof *timestamps);
  if (timestamps == NULL) {
    lstm_internal_log_refusal("There is no memory for the steps of a sequence.");
    return 1;
  }
  cell->timestamps = timestamps;

  // Then each step that is missing. units counts the ones that exist, also after a failure.
  while (cell->units < step_count) {
    struct lstm_cell_timestamp *timestamp = lstm_internal_cell_step_create(cell);
    if (timestamp == NULL) {
      lstm_internal_log_refusal("There is no memory for the steps of a sequence.");
      return 1;
    }
    cell->timestamps[cell->units] = timestamp;
    cell->units++;
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_cell_reset(struct lstm_cell *cell) {
  if (cell == NULL) {
    lstm_internal_log_refusal("There is no cell to reset.");
    return 1;
  }

  // Every cell has at least one step.
  struct lstm_cell_timestamp *first = cell->timestamps[0];
  for (int j = 0; j < cell->states_size; j++) {
    first->in_h->items[j] = 0.0;
    first->in_c->items[j] = 0.0;
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_are_finite(const double *values, int count) {
  for (int i = 0; i < count; i++) {
    if (!isfinite(values[i])) {
      return 0;
    }
  }
  return 1;
}

/**
 * Check what a sequence is run with, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *inputs
 *   The input of each step.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 when the sequence can run; otherwise 1.
 */
static int check_inputs(const struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  if (cell == NULL || inputs == NULL || step_count < 1) {
    lstm_internal_log_refusal("A sequence needs a cell, inputs and at least one step.");
    return 1;
  }
  if (lstm_internal_output_is_known(cell->output_kind) == 0) {
    lstm_internal_log_refusal("The cell's kind of output isn't one of enum lstm_output.");
    return 1;
  }
  for (int i = 0; i < step_count; i++) {
    if (inputs[i] == NULL || inputs[i]->capacity != cell->input_size) {
      lstm_internal_log_refusal("Each step needs a vector with input_size numbers.");
      return 1;
    }
    if (lstm_internal_are_finite(inputs[i]->items, cell->input_size) == 0) {
      lstm_internal_log_refusal("An input isn't a finite number.");
      return 1;
    }
  }
  return 0;
}

/**
 * Check the expected outputs of a sequence, and log the reason when they are refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *outputs
 *   The expected output of each step, NULL where there is none.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 when the cell can learn from them; otherwise 1.
 */
static int check_outputs(const struct lstm_cell *cell, struct vector *const *outputs, int step_count) {
  if (outputs == NULL) {
    lstm_internal_log_refusal("There are no expected outputs.");
    return 1;
  }
  int answer_count = 0;
  for (int i = 0; i < step_count; i++) {
    if (outputs[i] == NULL) {
      continue;
    }
    if (outputs[i]->capacity != cell->output_size) {
      lstm_internal_log_refusal("An expected output needs output_size numbers.");
      return 1;
    }
    if (lstm_internal_output_is_allowed(cell->output_kind, outputs[i]->items, cell->output_size) == 0) {
      lstm_internal_log_refusal("An expected output isn't finite, or isn't a probability where the cell gives one.");
      return 1;
    }
    answer_count++;
  }
  if (answer_count == 0) {
    lstm_internal_log_refusal("At least one step needs an expected output.");
    return 1;
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_run_step(struct lstm_cell *cell, int index, const double *input) {
  struct lstm_cell_timestamp *step = cell->timestamps[index];

  // It starts from what the step before it gave.
  if (index > 0) {
    const struct lstm_cell_timestamp *previous = cell->timestamps[index - 1];
    for (int j = 0; j < cell->states_size; j++) {
      step->in_h->items[j] = previous->out_h->items[j];
      step->in_c->items[j] = previous->out_c->items[j];
    }
  }

  // The gates read the input, followed by the hidden state.
  for (int k = 0; k < cell->input_size; k++) {
    step->cache_x->items[k] = input[k];
  }
  for (int j = 0; j < cell->states_size; j++) {
    step->cache_x->items[cell->input_size + j] = step->in_h->items[j];
  }
  lstm_internal_cell_compute_step(cell, step);

  // Whatever went wrong on the way, such as a sum that is too large, reaches the output.
  if (lstm_internal_are_finite(step->raw_output->items, cell->output_size) == 0) {
    lstm_internal_log_refusal("The output of a step isn't a finite number.");
    return 1;
  }
  return 0;
}

/**
 * Run a sequence whose inputs are checked.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param struct vector *const *inputs
 *   The input of each step.
 * @param int step_count
 *   How many steps there are.
 *
 * @return int
 *   0 on success; otherwise 1, and the cell holds no sequence.
 */
static int run_sequence(struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  cell->step_count = 0;
  if (lstm_internal_cell_reserve_steps(cell, step_count) != 0) {
    return 1;
  }
  for (int i = 0; i < step_count; i++) {
    if (lstm_internal_cell_run_step(cell, i, inputs[i]->items) != 0) {
      return 1;
    }
  }
  cell->step_count = step_count;
  return 0;
}

/** {@inheritdoc} */
int lstm_cell_forward(struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  if (check_inputs(cell, inputs, step_count) != 0) {
    return 1;
  }
  return run_sequence(cell, inputs, step_count);
}

/** {@inheritdoc} */
double lstm_internal_cell_compare_step(struct lstm_cell *cell, int index, const double *expected) {
  struct lstm_cell_timestamp *step = cell->timestamps[index];
  if (expected == NULL) {
    step->has_answer = 0;
    return 0.0;
  }
  step->has_answer = 1;
  return lstm_internal_output_loss(cell->output_kind, step->raw_output, expected, step->error);
}

/** {@inheritdoc} */
void lstm_internal_cell_add_gradients(struct lstm_cell *cell, double scale, const struct lstm_cell *next, struct lstm_cell_trainable_params *sum) {
  // When nothing comes after the last step, its states have no gradient from there.
  for (int j = 0; j < cell->states_size; j++) {
    cell->workspace->d_h->items[j] = (next == NULL) ? 0.0 : next->workspace->d_h->items[j];
    cell->workspace->d_c->items[j] = (next == NULL) ? 0.0 : next->workspace->d_c->items[j];
  }
  for (int i = cell->step_count - 1; i >= 0; i--) {
    lstm_internal_cell_compute_step_gradients(cell, cell->timestamps[i], scale, sum);
  }
}

/**
 * Compare the last sequence with its expected outputs, which are checked, and compute the gradient of its
 * loss.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its gradients are written.
 * @param struct vector *const *outputs
 *   The expected output of each step, NULL where there is none.
 *
 * @return struct lstm_cell_training_result
 *   How well the cell did.
 */
static struct lstm_cell_training_result measure_sequence(struct lstm_cell *cell, struct vector *const *outputs) {
  double loss_sum = 0.0;
  double accuracy_sum = 0.0;
  int answer_count = 0;
  for (int i = 0; i < cell->step_count; i++) {
    if (outputs[i] == NULL) {
      (void)lstm_internal_cell_compare_step(cell, i, NULL);
      continue;
    }
    loss_sum += lstm_internal_cell_compare_step(cell, i, outputs[i]->items);
    accuracy_sum += lstm_internal_output_accuracy(cell->output_kind, cell->timestamps[i]->output, outputs[i]->items);
    answer_count++;
  }

  // The loss is the mean over the answers, and so is its gradient.
  lstm_internal_parameters_clear(cell->gradients);
  lstm_internal_cell_add_gradients(cell, 1.0 / answer_count, NULL, cell->gradients);
  double loss = loss_sum / answer_count;
  double perplexity = (cell->output_kind == LSTM_OUTPUT_CLASS) ? exp(loss) : (double)NAN;
  struct lstm_cell_training_result result = {.loss = loss, .perplexity = perplexity, .accuracy = accuracy_sum / answer_count};
  return result;
}

/** {@inheritdoc} */
struct lstm_cell_trainable_params *lstm_cell_backward(struct lstm_cell *cell, struct vector *const *outputs) {
  if (cell == NULL || cell->step_count == 0) {
    lstm_internal_log_refusal("The backward pass needs a cell that has run a sequence.");
    return NULL;
  }
  if (check_outputs(cell, outputs, cell->step_count) != 0) {
    return NULL;
  }

  // The gradient is what the caller asked for. How well the cell did is lstm_cell_train()'s result.
  (void)measure_sequence(cell, outputs);
  return cell->gradients;
}

/**
 * Tell whether two groups of parameters belong to cells of the same sizes.
 *
 * A bias has as many numbers as its matrix has rows, so the counts also tell the columns.
 *
 * @param const struct lstm_cell_trainable_params *first
 *   The first group.
 * @param const struct lstm_cell_trainable_params *second
 *   The second one.
 *
 * @return int
 *   1 when each weight of the one has its partner in the other; otherwise 0.
 */
static int have_same_sizes(const struct lstm_cell_trainable_params *first, const struct lstm_cell_trainable_params *second) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list first_block = lstm_internal_parameters_list(first, index);
    struct lstm_number_list second_block = lstm_internal_parameters_list(second, index);
    if (first_block.count != second_block.count) {
      return 0;
    }
  }
  return 1;
}

/** {@inheritdoc} */
int lstm_internal_cell_is_update_finite(const struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients) {
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list weights = lstm_internal_parameters_list(cell->params, index);
    struct lstm_number_list gradient = lstm_internal_parameters_list(gradients, index);
    for (size_t i = 0; i < weights.count; i++) {
      double change = cell->learning_rate * gradient.values[i];
      if (!isfinite(weights.values[i] - change)) {
        return 0;
      }
    }
  }
  return 1;
}

/** {@inheritdoc} */
int lstm_cell_update_trainable_params(struct lstm_cell *cell, const struct lstm_cell_trainable_params *gradients) {
  if (cell == NULL || gradients == NULL) {
    lstm_internal_log_refusal("An update needs a cell and a gradient.");
    return 1;
  }

  if (have_same_sizes(cell->params, gradients) == 0) {
    lstm_internal_log_refusal("The gradient comes from a cell of other sizes.");
    return 1;
  }

  // First look at all of them, so that a refusal leaves no weight changed.
  if (lstm_internal_cell_is_update_finite(cell, gradients) == 0) {
    lstm_internal_log_refusal("An update would make a weight that isn't a finite number. The learning rate may be too high.");
    return 1;
  }
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list weights = lstm_internal_parameters_list(cell->params, index);
    struct lstm_number_list gradient = lstm_internal_parameters_list(gradients, index);
    for (size_t i = 0; i < weights.count; i++) {
      double change = cell->learning_rate * gradient.values[i];
      weights.values[i] -= change;
    }
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_cell_training_result *lstm_cell_train(struct lstm_cell *cell, struct vector *const *inputs, struct vector *const *outputs, int step_count) {
  // Refuse a wrong call before anything changes.
  if (check_inputs(cell, inputs, step_count) != 0) {
    return NULL;
  }
  if (check_outputs(cell, outputs, step_count) != 0) {
    return NULL;
  }
  struct lstm_cell_training_result *result = lstm_internal_training_result_create();
  if (result == NULL) {
    lstm_internal_log_refusal("There is no memory for a training result.");
    return NULL;
  }

  // The sequence starts without a memory. It refuses only a missing cell.
  (void)lstm_cell_reset(cell);
  if (run_sequence(cell, inputs, step_count) != 0) {
    lstm_cell_training_result_destroy(result);
    return NULL;
  }

  // How well the cell did, and one step against the gradient.
  *result = measure_sequence(cell, outputs);
  if (!isfinite(result->loss)) {
    lstm_internal_log_refusal("The loss isn't a finite number.");
    lstm_cell_training_result_destroy(result);
    return NULL;
  }
  if (lstm_cell_update_trainable_params(cell, cell->gradients) != 0) {
    lstm_cell_training_result_destroy(result);
    return NULL;
  }
  return result;
}
