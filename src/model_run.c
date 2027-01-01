/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file model_run.c
 * @brief One sequence in a model: forward to its outputs, the comparison with the expected ones,
 *   and back with the gradient. A pair does the same with its decoder.
 */

#include <num.h>
#include "../include/lstm_model.h"
#include "check.h"
#include "model.h"
#include "output.h"

/** {@inheritdoc} */
enum lstm_status lstm_internal_model_run(struct lstm_model *model, const struct matrix *input, const struct lstm_states *first_states, struct lstm_states *last_states) {
  enum lstm_status status = lstm_internal_model_reserve(model, input->row_count);
  if (status != LSTM_OK) {
    return status;
  }
  const struct lstm_forward_pass pass = {.input = input, .first_states = first_states, .last_states = last_states, .hidden_states = NULL};
  status = lstm_cell_forward(model->cell, &pass);
  if (status != LSTM_OK) {
    return status;
  }

  // The output layer takes all steps at once, and then each one is shown.
  const struct dense_forward_pass output_pass = {.input = model->cell->steps.hidden_states, .output = model->raw_outputs, .row_count = input->row_count};
  lstm_internal_layer_go_forward(model->output_layer, &output_pass);
  size_t output_size = model->options.output_size;
  for (size_t step = 0; step < input->row_count && status == LSTM_OK; step++) {
    const double *raw_output = &model->raw_outputs[step * output_size];
    status = lstm_internal_output_show(model->options.output, raw_output, &model->outputs[step * output_size], output_size);
  }
  return status;
}

/** {@inheritdoc} */
double lstm_internal_model_compare(const struct lstm_model *model, const struct matrix *expected) {
  size_t output_size = model->options.output_size;
  size_t first_step = model->cell->step_count - expected->row_count;
  double loss_sum = 0.0;
  for (size_t row = 0; row < expected->row_count; row++) {
    const double *raw_output = &model->raw_outputs[(first_step + row) * output_size];
    const double *expected_row = matrix_view_row(expected, row);
    loss_sum += lstm_internal_output_compare(model->options.output, raw_output, expected_row, &model->d_outputs[row * output_size], output_size);
  }
  return loss_sum / (double)expected->row_count;
}

/** {@inheritdoc} */
size_t lstm_internal_model_count_right(const struct lstm_model *model, const struct matrix *expected) {
  size_t output_size = model->options.output_size;
  size_t first_step = model->cell->step_count - expected->row_count;
  size_t right_count = 0;
  for (size_t row = 0; row < expected->row_count; row++) {
    const double *output = &model->outputs[(first_step + row) * output_size];
    const double *expected_row = matrix_view_row(expected, row);
    right_count += lstm_internal_output_count_right(model->options.output, output, expected_row, output_size);
  }
  return right_count;
}

/** {@inheritdoc} */
void lstm_internal_model_go_back(const struct lstm_model *model, double share, size_t expected_count) {
  num_scale(share, model->d_outputs, model->d_outputs, expected_count * model->options.output_size);
  size_t first_step = model->cell->step_count - expected_count;
  const double *hidden_states = lstm_internal_cell_get_part(model->cell, LSTM_STEP_HIDDEN_STATE, first_step);
  const struct dense_backward_pass pass = {.input = hidden_states, .d_output = model->d_outputs, .d_input = model->d_hidden_states, .row_count = expected_count};
  lstm_internal_layer_go_back(model->output_layer, &pass);
  const struct lstm_way_back way = {.d_hidden_states = model->d_hidden_states, .read_count = expected_count};
  lstm_internal_cell_go_back(model->cell, &way);
}

/** {@inheritdoc} */
void lstm_internal_model_clear_gradient(const struct lstm_model *model) {
  lstm_internal_cell_clear_gradient(model->cell);
  const struct lstm_layer output_layer = lstm_internal_model_find_output(model);
  lstm_internal_layer_clear_gradient(&output_layer);
}

/** {@inheritdoc} */
enum lstm_status lstm_model_predict(struct lstm_model *model, const struct matrix *input, struct matrix **output_out) {
  if (output_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  *output_out = NULL;
  if (model == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = lstm_internal_check_input(input, model->options.input_size);
  if (status != LSTM_OK) {
    return status;
  }
  status = lstm_internal_model_run(model, input, NULL, NULL);
  if (status != LSTM_OK) {
    return status;
  }
  *output_out = matrix_create_from_array(model->outputs, input->row_count, model->options.output_size);
  return (*output_out == NULL) ? LSTM_NO_MEMORY : LSTM_OK;
}
