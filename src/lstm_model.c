#include <math.h>
#include <allocator.h>
#include <logger.h>
#include "../include/lstm.h"
#include "lstm_cell_internal.h"
#include "lstm_cell_trainable_params.h"
#include "lstm_model_internal.h"
#include "lstm_output.h"

/**
 * Log why a call is refused.
 *
 * @param const char *reason
 *   The reason.
 */
static void log_refusal(const char *reason) {
  logger_log(LOGGER_ERROR, "lstm", reason, 0);
}

/** {@inheritdoc} */
struct lstm_model *lstm_model_create_zeros(const struct lstm_model_options *options) {
  if (options == NULL) {
    log_refusal("A new model needs its options.");
    return NULL;
  }
  if (lstm_output_is_known(options->output) == 0) {
    log_refusal("The model's kind of output isn't one of enum lstm_output.");
    return NULL;
  }
  if (!isfinite(options->gradient_limit) || options->gradient_limit < 0.0) {
    log_refusal("A model's gradient limit must be a finite number that isn't negative.");
    return NULL;
  }
  struct lstm_model *model = allocator_allocate(1, sizeof *model);
  if (model == NULL) {
    log_refusal("There is no memory for a model.");
    return NULL;
  }

  // The cell looks at the other options, and says what is wrong with them.
  model->cell = lstm_cell_create_zeros(1, options->input_size, options->output_size, options->states_size, options->learning_rate);
  if (model->cell == NULL) {
    allocator_free(model);
    return NULL;
  }
  model->cell->output_kind = options->output;
  model->gradient_limit = options->gradient_limit;
  return model;
}

/** {@inheritdoc} */
struct lstm_model *lstm_model_create(const struct lstm_model_options *options, vector_uniform_function uniform, void *state) {
  if (uniform == NULL) {
    log_refusal("A new model needs a generator for its weights.");
    return NULL;
  }
  struct lstm_model *model = lstm_model_create_zeros(options);
  if (model == NULL) {
    return NULL;
  }

  // It refuses only a missing generator.
  (void)lstm_cell_trainable_params_start(model->cell->params, uniform, state);
  return model;
}

/** {@inheritdoc} */
void lstm_model_destroy(struct lstm_model *model) {
  if (model == NULL) {
    return;
  }
  lstm_cell_destroy(model->cell);
  allocator_free(model);
}

/**
 * Give one row of a matrix.
 *
 * @param const struct matrix *matrix
 *   The matrix.
 * @param int row
 *   The row, counted from 0.
 *
 * @return const double*
 *   Its first number.
 */
static const double *get_row(const struct matrix *matrix, int row) {
  return &matrix->items[(size_t)row * (size_t)matrix->columns];
}

/**
 * Check the input of a sequence, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The model's cell.
 * @param const struct matrix *input
 *   The input.
 *
 * @return int
 *   0 when the sequence can run; otherwise 1.
 */
static int check_input(const struct lstm_cell *cell, const struct matrix *input) {
  if (input == NULL || input->rows < 1 || input->columns != cell->input_size) {
    log_refusal("A sequence needs a matrix with input_size columns, and a row for each step.");
    return 1;
  }
  for (int row = 0; row < input->rows; row++) {
    const double *numbers = get_row(input, row);
    if (lstm_cell_are_finite(numbers, cell->input_size) == 0) {
      log_refusal("An input of a sequence isn't a finite number.");
      return 1;
    }
  }
  return 0;
}

/**
 * Check the expected output of a sequence, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The model's cell.
 * @param const struct matrix *expected
 *   The expected output.
 * @param int step_count
 *   How many steps the sequence has.
 *
 * @return int
 *   0 when the model can learn from it; otherwise 1.
 */
static int check_expected(const struct lstm_cell *cell, const struct matrix *expected, int step_count) {
  if (expected == NULL || expected->columns != cell->output_size) {
    log_refusal("A sequence needs a matrix of expected outputs with output_size columns.");
    return 1;
  }
  if (expected->rows < 1 || expected->rows > step_count) {
    log_refusal("A sequence needs from one expected output to as many as it has steps.");
    return 1;
  }
  for (int row = 0; row < expected->rows; row++) {
    const double *answer = get_row(expected, row);
    if (lstm_output_accepts(cell->output_kind, answer, cell->output_size) == 0) {
      log_refusal("An expected output of a sequence isn't finite, or isn't a probability where the model gives one.");
      return 1;
    }
  }
  return 0;
}

/**
 * Run a sequence that is checked through the cell, which has room for it.
 *
 * @param struct lstm_cell *cell
 *   The model's cell.
 * @param const struct matrix *input
 *   The input.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
static int run_sequence(struct lstm_cell *cell, const struct matrix *input) {
  for (int step = 0; step < input->rows; step++) {
    const double *numbers = get_row(input, step);
    if (lstm_cell_run_step(cell, step, numbers) != 0) {
      return 1;
    }
  }
  cell->step_count = input->rows;
  return 0;
}

/**
 * Compare the sequence that ran last with its expected output, and add its gradient to the cell's.
 *
 * @param struct lstm_cell *cell
 *   The model's cell.
 * @param const struct matrix *expected
 *   The expected output. Its rows belong to the last steps.
 * @param double share
 *   The sequence's share of the update: 1 divided by the number of sequences.
 *
 * @return double
 *   The sequence's loss, the mean over its expected outputs.
 */
static double learn_sequence(struct lstm_cell *cell, const struct matrix *expected, double share) {
  int first_answer = cell->step_count - expected->rows;
  double loss_sum = 0.0;
  for (int step = 0; step < cell->step_count; step++) {
    const double *answer = (step < first_answer) ? NULL : get_row(expected, step - first_answer);
    loss_sum += lstm_cell_compare_step(cell, step, answer);
  }
  lstm_cell_add_gradients(cell, share / expected->rows, cell->gradients);
  return loss_sum / expected->rows;
}

/**
 * Shorten a gradient that is longer than a limit to the limit's length. Its direction stays.
 *
 * Every number is divided by the largest one first, so that no square overflows. A gradient that isn't
 * finite stays as it is, and the update refuses it.
 *
 * @param struct lstm_cell_trainable_params *gradients
 *   The gradient by all weights and biases.
 * @param double limit
 *   The limit, more than 0.
 */
static void limit_gradient(struct lstm_cell_trainable_params *gradients, double limit) {
  double largest = 0.0;
  for (int index = 0; index < LSTM_CELL_PARAMS_BLOCK_COUNT; index++) {
    struct lstm_cell_params_block block = lstm_cell_trainable_params_block(gradients, index);
    for (size_t i = 0; i < block.count; i++) {
      double size = fabs(block.values[i]);
      largest = fmax(largest, size);
    }
  }
  if (largest == 0.0) {
    return;
  }

  // The length, in units of the largest number.
  double square_sum = 0.0;
  for (int index = 0; index < LSTM_CELL_PARAMS_BLOCK_COUNT; index++) {
    struct lstm_cell_params_block block = lstm_cell_trainable_params_block(gradients, index);
    for (size_t i = 0; i < block.count; i++) {
      double part = block.values[i] / largest;
      square_sum += part * part;
    }
  }
  double length = sqrt(square_sum);
  if (!(largest * length > limit)) {
    return;
  }
  for (int index = 0; index < LSTM_CELL_PARAMS_BLOCK_COUNT; index++) {
    struct lstm_cell_params_block block = lstm_cell_trainable_params_block(gradients, index);
    for (size_t i = 0; i < block.count; i++) {
      double part = block.values[i] / largest;
      block.values[i] = part * (limit / length);
    }
  }
}

/** {@inheritdoc} */
int lstm_model_train(struct lstm_model *model, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out) {
  if (model == NULL) {
    log_refusal("There is no model to train.");
    return 1;
  }
  if (inputs == NULL || expected == NULL || sequence_count == 0) {
    log_refusal("A training needs at least one sequence, with its input and its expected output.");
    return 1;
  }

  // Look at every sequence before the first one runs, and make room for the longest.
  struct lstm_cell *cell = model->cell;
  int most_steps = 0;
  for (size_t i = 0; i < sequence_count; i++) {
    if (check_input(cell, inputs[i]) != 0 || check_expected(cell, expected[i], inputs[i]->rows) != 0) {
      return 1;
    }
    most_steps = (inputs[i]->rows > most_steps) ? inputs[i]->rows : most_steps;
  }
  if (lstm_cell_reserve_steps(cell, most_steps) != 0) {
    return 1;
  }

  // The mean of the losses, and its gradient.
  double share = 1.0 / (double)sequence_count;
  double loss_sum = 0.0;
  lstm_cell_trainable_params_clear(cell->gradients);
  for (size_t i = 0; i < sequence_count; i++) {
    if (run_sequence(cell, inputs[i]) != 0) {
      return 1;
    }
    loss_sum += learn_sequence(cell, expected[i], share);
  }
  double loss = loss_sum * share;
  if (!isfinite(loss)) {
    log_refusal("The loss of a training isn't a finite number.");
    return 1;
  }

  // One step against it. The cell refuses a step that would make a weight that isn't finite.
  if (model->gradient_limit > 0.0) {
    limit_gradient(cell->gradients, model->gradient_limit);
  }
  if (lstm_cell_update_trainable_params(cell, cell->gradients) != 0) {
    return 1;
  }
  if (loss_out != NULL) {
    *loss_out = loss;
  }
  return 0;
}

/** {@inheritdoc} */
struct matrix *lstm_model_predict(struct lstm_model *model, const struct matrix *input) {
  if (model == NULL) {
    log_refusal("There is no model to predict with.");
    return NULL;
  }
  struct lstm_cell *cell = model->cell;
  if (check_input(cell, input) != 0 || lstm_cell_reserve_steps(cell, input->rows) != 0) {
    return NULL;
  }
  if (run_sequence(cell, input) != 0) {
    return NULL;
  }

  // A row for each step.
  struct matrix *output = matrix_create(input->rows, cell->output_size);
  if (output == NULL) {
    log_refusal("There is no memory for a prediction.");
    return NULL;
  }
  for (int step = 0; step < output->rows; step++) {
    double *row = &output->items[(size_t)step * (size_t)output->columns];
    for (int i = 0; i < output->columns; i++) {
      row[i] = cell->timestamps[step]->output->items[i];
    }
  }
  return output;
}
