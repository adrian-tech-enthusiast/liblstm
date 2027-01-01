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
 * @file model_train.c
 * @brief Examples in a model: the gradient of their mean loss, the simple training with it, and how
 *   many answers are right.
 */

#include <math.h>
#include <stdbool.h>
#include <num.h>
#include "../include/lstm_model.h"
#include "examples.h"
#include "model.h"
#include "update.h"

/**
 * Check the examples of a training, and make room for the longest one.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param const struct lstm_example *examples
 *   The examples, or NULL.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE, LSTM_NO_PROBABILITY, or LSTM_NO_MEMORY.
 */
static enum lstm_status prepare_examples(struct lstm_model *model, const struct lstm_example *examples, size_t example_count) {
  const struct lstm_model_options *options = &model->options;
  const struct lstm_example_form form = {.input_size = options->input_size, .output_size = options->output_size, .output = options->output, .is_answer_inside = true};
  enum lstm_status status = lstm_internal_examples_check(&form, examples, example_count);
  if (status != LSTM_OK) {
    return status;
  }
  struct lstm_longest longest = lstm_internal_examples_find_longest(examples, example_count);
  return lstm_internal_model_reserve(model, longest.input_steps);
}

/**
 * Run every example, and calculate the mean of their losses with its gradient.
 *
 * @param struct lstm_model *model
 *   The model. Its gradient is written.
 * @param const struct lstm_example *examples
 *   The examples, which are checked.
 * @param size_t example_count
 *   How many there are.
 * @param double *loss_out
 *   Receives the mean loss, which may not be finite.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_RESULT_NOT_FINITE, or LSTM_NO_MEMORY.
 */
static enum lstm_status learn_examples(struct lstm_model *model, const struct lstm_example *examples, size_t example_count, double *loss_out) {
  double share = 1.0 / (double)example_count;
  double loss_sum = 0.0;
  lstm_internal_model_clear_gradient(model);
  for (size_t i = 0; i < example_count; i++) {
    enum lstm_status status = lstm_internal_model_run(model, examples[i].input, NULL, NULL);
    if (status != LSTM_OK) {
      return status;
    }
    size_t expected_count = examples[i].expected->row_count;
    loss_sum += lstm_internal_model_compare(model, examples[i].expected);
    lstm_internal_model_go_back(model, share / (double)expected_count, expected_count);
  }
  *loss_out = loss_sum * share;
  return LSTM_OK;
}

/**
 * Check some examples, and calculate the mean of their losses with its gradient.
 *
 * @param struct lstm_model *model
 *   The model, or NULL. Its gradient is written.
 * @param const struct lstm_example *examples
 *   The examples, or NULL.
 * @param size_t example_count
 *   How many there are.
 * @param double *loss_out
 *   Receives the mean loss, which may not be finite.
 *
 * @return enum lstm_status
 *   LSTM_OK, or the refusal.
 */
static enum lstm_status compute_mean_gradient(struct lstm_model *model, const struct lstm_example *examples, size_t example_count, double *loss_out) {
  if (model == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = prepare_examples(model, examples, example_count);
  return (status == LSTM_OK) ? learn_examples(model, examples, example_count, loss_out) : status;
}

/** {@inheritdoc} */
enum lstm_status lstm_model_compute_gradient(struct lstm_model *model, const struct lstm_example *example, double *loss_out) {
  double loss = 0.0;
  enum lstm_status status = compute_mean_gradient(model, example, 1, &loss);
  if (status != LSTM_OK) {
    return status;
  }
  struct parameter_block blocks[LSTM_MODEL_BLOCKS];
  size_t block_count = lstm_model_list_parameters(model, blocks, LSTM_MODEL_BLOCKS);
  status = lstm_internal_update_prepare(loss, PARAMETER_NO_LIMIT, blocks, block_count);
  if (status == LSTM_OK && loss_out != NULL) {
    *loss_out = loss;
  }
  return status;
}

/** {@inheritdoc} */
enum lstm_status lstm_model_train(struct lstm_model *model, const struct lstm_example *examples, size_t example_count, double *loss_out) {
  if (model == NULL || model->options.learning_rate == 0.0 || model->options.gradient_limit == 0.0) {
    return LSTM_BAD_ARGUMENT;
  }
  double loss = 0.0;
  enum lstm_status status = compute_mean_gradient(model, examples, example_count, &loss);
  if (status != LSTM_OK) {
    return status;
  }
  struct parameter_block blocks[LSTM_MODEL_BLOCKS];
  size_t block_count = lstm_model_list_parameters(model, blocks, LSTM_MODEL_BLOCKS);
  status = lstm_internal_update_prepare(loss, model->options.gradient_limit, blocks, block_count);
  if (status != LSTM_OK) {
    return status;
  }
  if (!lstm_internal_update_is_finite(model->options.learning_rate, blocks, block_count)) {
    return LSTM_RESULT_NOT_FINITE;
  }
  lstm_internal_update_run(model->options.learning_rate, blocks, block_count);
  if (loss_out != NULL) {
    *loss_out = loss;
  }
  return LSTM_OK;
}

/**
 * Give the share of right answers.
 *
 * @param const struct lstm_model *model
 *   The model.
 * @param size_t right_count
 *   How many answers are right.
 * @param size_t row_count
 *   How many rows the expected outputs have together.
 *
 * @return double
 *   The share, or NaN for numbers, which are neither right nor wrong.
 */
static double find_right_share(const struct lstm_model *model, size_t right_count, size_t row_count) {
  if (model->options.output == LSTM_OUTPUT_NUMBER) {
    return (double)NAN;
  }

  // A row with classes is one answer, and one with yes or no has an answer in each column.
  size_t row_answers = (model->options.output == LSTM_OUTPUT_CLASS) ? 1 : model->options.output_size;
  return (double)right_count / ((double)row_count * (double)row_answers);
}

/** {@inheritdoc} */
enum lstm_status lstm_model_measure(struct lstm_model *model, const struct lstm_example *examples, size_t example_count, struct lstm_measure *measure_out) {
  if (model == NULL || measure_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = prepare_examples(model, examples, example_count);
  size_t right_count = 0;
  double loss_sum = 0.0;
  for (size_t i = 0; i < example_count && status == LSTM_OK; i++) {
    status = lstm_internal_model_run(model, examples[i].input, NULL, NULL);
    if (status == LSTM_OK) {
      loss_sum += lstm_internal_model_compare(model, examples[i].expected);
      right_count += lstm_internal_model_count_right(model, examples[i].expected);
    }
  }
  if (status != LSTM_OK) {
    return status;
  }
  double loss = loss_sum * (1.0 / (double)example_count);
  if (!num_is_finite(loss)) {
    return LSTM_RESULT_NOT_FINITE;
  }
  size_t row_count = lstm_internal_examples_count_rows(examples, example_count);
  measure_out->loss = loss;
  measure_out->right_share = find_right_share(model, right_count, row_count);
  return LSTM_OK;
}
