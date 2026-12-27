#include <math.h>
#include <allocator.h>
#include "../include/lstm.h"
#include "lstm_cell.h"
#include "lstm_cell_parameters.h"
#include "lstm_gradient_limit.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_output.h"
#include "lstm_sequence.h"

/** {@inheritdoc} */
struct lstm_model *lstm_internal_model_create_zeros(const struct lstm_model_options *options) {
  if (options == NULL) {
    lstm_internal_log_refusal("A new model needs its options.");
    return NULL;
  }
  if (lstm_internal_output_is_known(options->output) == 0) {
    lstm_internal_log_refusal("The model's kind of output isn't one of enum lstm_output.");
    return NULL;
  }
  if (!isfinite(options->gradient_limit) || options->gradient_limit < 0.0) {
    lstm_internal_log_refusal("A model's gradient limit must be a finite number that isn't negative.");
    return NULL;
  }
  struct lstm_model *model = allocator_allocate(1, sizeof *model);
  if (model == NULL) {
    lstm_internal_log_refusal("There is no memory for a model.");
    return NULL;
  }

  // The cell looks at the other options, and says what is wrong with them.
  model->cell = lstm_internal_cell_create_zeros(1, options->input_size, options->output_size, options->states_size, options->learning_rate);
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
    lstm_internal_log_refusal("A new model needs a generator for its weights.");
    return NULL;
  }
  struct lstm_model *model = lstm_internal_model_create_zeros(options);
  if (model == NULL) {
    return NULL;
  }
  lstm_internal_parameters_draw(model->cell->params, uniform, state);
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

/** {@inheritdoc} */
int lstm_model_train(struct lstm_model *model, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out) {
  if (model == NULL) {
    lstm_internal_log_refusal("There is no model to train.");
    return 1;
  }
  if (inputs == NULL || expected == NULL || sequence_count == 0) {
    lstm_internal_log_refusal("A training needs at least one sequence, with its input and its expected output.");
    return 1;
  }

  // Look at every sequence before the first one runs, and make room for the longest.
  struct lstm_cell *cell = model->cell;
  int most_steps = 0;
  for (size_t i = 0; i < sequence_count; i++) {
    if (lstm_internal_sequence_check_input(cell, inputs[i]) != 0 || lstm_internal_sequence_check_expected(cell, expected[i], inputs[i]->rows) != 0) {
      return 1;
    }
    most_steps = (inputs[i]->rows > most_steps) ? inputs[i]->rows : most_steps;
  }
  if (lstm_internal_cell_reserve_steps(cell, most_steps) != 0) {
    return 1;
  }

  // The mean of the losses, and its gradient.
  double share = 1.0 / (double)sequence_count;
  double loss_sum = 0.0;
  lstm_internal_parameters_clear(cell->gradients);
  for (size_t i = 0; i < sequence_count; i++) {
    if (lstm_internal_sequence_run(cell, inputs[i]) != 0) {
      return 1;
    }
    loss_sum += learn_sequence(cell, expected[i], share);
  }
  double loss = loss_sum * share;
  if (!isfinite(loss)) {
    lstm_internal_log_refusal("The loss of a training isn't a finite number.");
    return 1;
  }

  // One step against it. The cell refuses a step that would make a weight that isn't finite.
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
struct matrix *lstm_model_predict(struct lstm_model *model, const struct matrix *input) {
  if (model == NULL) {
    lstm_internal_log_refusal("There is no model to predict with.");
    return NULL;
  }
  struct lstm_cell *cell = model->cell;
  if (lstm_internal_sequence_check_input(cell, input) != 0 || lstm_internal_cell_reserve_steps(cell, input->rows) != 0) {
    return NULL;
  }
  if (lstm_internal_sequence_run(cell, input) != 0) {
    return NULL;
  }

  // A row for each step.
  struct matrix *output = matrix_create(input->rows, cell->output_size);
  if (output == NULL) {
    lstm_internal_log_refusal("There is no memory for a prediction.");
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
