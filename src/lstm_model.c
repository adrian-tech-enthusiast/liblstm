/**
 * @file lstm_model.c
 * @brief The model that most programs use: a cell that learns from many sequences at once, and predicts.
 *   One update is one step of gradient descent, against the gradient of the mean of all losses.
 */

#include <math.h>
#include <allocator.h>
#include <num.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_parameters.h"
#include "lstm_gradient_limit.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_sequence.h"

/**
 * Check the options that the cell doesn't check itself, and log the reason when they are refused.
 *
 * @param const struct lstm_model_options *options
 *   The options.
 *
 * @return int
 *   0 when a model can have them; otherwise 1.
 */
static int check_options(const struct lstm_model_options *options) {
  if (options == NULL) {
    return lstm_internal_refuse("A new model needs its options.");
  }
  if (!num_is_finite_non_negative(options->gradient_limit)) {
    return lstm_internal_refuse("A model's gradient limit must be a finite number that isn't negative.");
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_model* lstm_internal_model_create_zeros(const struct lstm_model_options *options) {
  if (check_options(options) != 0) {
    return NULL;
  }
  struct lstm_model *model = allocator_allocate(1, sizeof(*model));
  if (model == NULL) {
    lstm_internal_log_refusal("There is no memory for a model.");
    return NULL;
  }

  // The cell checks its own options, and says what is wrong with them.
  const struct lstm_cell_options cell_options = {
    .input_size = options->input_size,
    .states_size = options->states_size,
    .output_size = options->output_size,
    .output = options->output,
    .learning_rate = options->learning_rate,
  };
  model->cell = lstm_internal_cell_create_zeros(&cell_options);
  if (model->cell == NULL) {
    allocator_free(model);
    return NULL;
  }
  model->gradient_limit = options->gradient_limit;
  return model;
}

/** {@inheritdoc} */
struct lstm_model* lstm_model_create(const struct lstm_model_options *options, vector_uniform_function uniform, void *state) {
  if (uniform == NULL) {
    lstm_internal_log_refusal("A new model needs a generator for its weights.");
    return NULL;
  }
  struct lstm_model *model = lstm_internal_model_create_zeros(options);
  if (model == NULL) {
    return NULL;
  }
  if (lstm_internal_parameters_draw(model->cell->params, uniform, state) != 0) {
    lstm_model_destroy(model);
    return NULL;
  }
  return model;
}

/** {@inheritdoc} */
struct lstm_model_options lstm_internal_model_get_options(const struct lstm_model *model) {
  const struct lstm_cell *cell = model->cell;
  struct lstm_model_options options = {
    .input_size = cell->input_size,
    .states_size = cell->states_size,
    .output_size = cell->output_size,
    .output = cell->output_kind,
    .learning_rate = cell->learning_rate,
    .gradient_limit = model->gradient_limit,
  };
  return options;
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
 * Check every sequence of an update before the first one runs, and make room for the longest.
 *
 * @param struct lstm_cell *cell
 *   The model's cell.
 * @param const struct lstm_batch *batch
 *   The sequences.
 *
 * @return int
 *   0 when the cell can learn from them; otherwise 1, and the reason is logged.
 */
static int prepare_batch(struct lstm_cell *cell, const struct lstm_batch *batch) {
  if (lstm_internal_batch_check_lists(batch) != 0) {
    return 1;
  }
  for (size_t i = 0; i < batch->count; i++) {
    if (lstm_internal_sequence_check_input(cell, batch->inputs[i]) != 0) {
      return 1;
    }
    if (lstm_internal_sequence_check_expected(cell, batch->expected[i], batch->inputs[i]->rows) != 0) {
      return 1;
    }
  }
  int most_steps = lstm_internal_sequence_find_most_rows(batch->inputs, batch->count);
  return lstm_internal_cell_reserve_steps(cell, most_steps);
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
    const double *answer = (step < first_answer) ? NULL : lstm_internal_sequence_row(expected, step - first_answer);
    loss_sum += lstm_internal_cell_compare_step(cell, step, answer);
  }
  lstm_internal_cell_add_gradients(cell, share / expected->rows, NULL, cell->gradients);
  return loss_sum / expected->rows;
}

/**
 * Run every sequence of an update, and compute the mean of their losses with its gradient.
 *
 * @param struct lstm_cell *cell
 *   The model's cell, with room for the longest sequence. Its gradients are written.
 * @param const struct lstm_batch *batch
 *   The sequences, which are checked.
 * @param double *loss_out
 *   Where the mean loss is written, on success only.
 *
 * @return int
 *   0 on success; otherwise 1, when an output or the loss isn't a finite number, and the reason is
 *   logged.
 */
static int learn_batch(struct lstm_cell *cell, const struct lstm_batch *batch, double *loss_out) {
  double share = 1.0 / (double)batch->count;
  double loss_sum = 0.0;
  lstm_internal_parameters_clear(cell->gradients);
  for (size_t i = 0; i < batch->count; i++) {
    if (lstm_internal_sequence_run(cell, batch->inputs[i]) != 0) {
      return 1;
    }
    loss_sum += learn_sequence(cell, batch->expected[i], share);
  }
  double loss = loss_sum * share;
  if (!isfinite(loss)) {
    return lstm_internal_refuse("The loss of a training isn't a finite number.");
  }
  *loss_out = loss;
  return 0;
}

/** {@inheritdoc} */
int lstm_model_train(struct lstm_model *model, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out) {
  if (model == NULL) {
    return lstm_internal_refuse("There is no model to train.");
  }
  struct lstm_cell *cell = model->cell;
  struct lstm_batch batch = {.inputs = inputs, .expected = expected, .count = sequence_count};
  if (prepare_batch(cell, &batch) != 0) {
    return 1;
  }
  double loss = 0.0;
  if (learn_batch(cell, &batch, &loss) != 0) {
    return 1;
  }

  // The cell refuses a step that would make a weight that isn't finite.
  lstm_internal_gradient_limit(&cell->gradients, 1, model->gradient_limit);
  if (lstm_cell_update_trainable_params(cell, cell->gradients) != 0) {
    return 1;
  }
  if (loss_out != NULL) {
    *loss_out = loss;
  }
  return 0;
}

/** {@inheritdoc} */
struct matrix* lstm_model_predict(struct lstm_model *model, const struct matrix *input) {
  if (model == NULL) {
    lstm_internal_log_refusal("There is no model to predict with.");
    return NULL;
  }
  struct lstm_cell *cell = model->cell;
  if (lstm_internal_sequence_check_input(cell, input) != 0) {
    return NULL;
  }
  if (lstm_internal_cell_reserve_steps(cell, input->rows) != 0 || lstm_internal_sequence_run(cell, input) != 0) {
    return NULL;
  }
  struct matrix *output = matrix_create(input->rows, cell->output_size);
  if (output == NULL) {
    lstm_internal_log_refusal("There is no memory for a prediction.");
    return NULL;
  }
  for (int step = 0; step < output->rows; step++) {
    lstm_internal_sequence_write_row(output, step, cell->steps[step]->output);
  }
  return output;
}
