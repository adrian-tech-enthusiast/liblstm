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
 * @file pair_train.c
 * @brief Questions and answers in a pair: the encoder reads, and the decoder starts from its last
 *   states and writes. The two learn together, and nothing but the two states goes between them.
 */

#include <stdbool.h>
#include <num.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_pair.h"
#include "check.h"
#include "examples.h"
#include "output.h"
#include "pair.h"
#include "update.h"

/**
 * Let the encoder read a question. Its last states then stand in the pair.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct matrix *question
 *   The question, which is checked.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_RESULT_NOT_FINITE, or LSTM_NO_MEMORY.
 */
static enum lstm_status read_question(struct lstm_pair *pair, const struct matrix *question) {
  const struct lstm_forward_pass pass = {.input = question, .first_states = NULL, .last_states = &pair->states, .hidden_states = NULL};
  return lstm_cell_forward(pair->encoder, &pass);
}

/**
 * Let the encoder read a question, and the decoder run through its right answer. At its first step
 * the decoder reads zeros, and then the row of the answer for the step before, whatever it has said
 * itself.
 *
 * @param struct lstm_pair *pair
 *   The pair, with room for both.
 * @param const struct lstm_example *example
 *   The question and its answer, which are checked.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_RESULT_NOT_FINITE.
 */
static enum lstm_status run_example(struct lstm_pair *pair, const struct lstm_example *example) {
  enum lstm_status status = read_question(pair, example->input);
  if (status != LSTM_OK) {
    return status;
  }
  const struct matrix *answer = example->expected;
  size_t class_count = answer->column_count;
  num_clear(pair->read_classes, class_count);
  num_copy(answer->items, &pair->read_classes[class_count], (answer->row_count - 1) * class_count);
  const struct matrix read = {.items = pair->read_classes, .row_count = answer->row_count, .column_count = class_count};
  return lstm_internal_model_run(pair->decoder, &read, &pair->states, NULL);
}

/**
 * Add the gradient of the loss of an answer to those of both halves: back through the decoder, and
 * from its first states through the encoder.
 *
 * @param const struct lstm_pair *pair
 *   The pair, after the answer was compared.
 * @param double share
 *   What the gradient is multiplied with: the share that one step of the answer has.
 * @param size_t answer_steps
 *   How many steps the answer has.
 */
static void go_back(const struct lstm_pair *pair, double share, size_t answer_steps) {
  const struct lstm_cell *decoder = pair->decoder->cell;
  size_t states_size = decoder->shape.states_size;
  lstm_internal_model_go_back(pair->decoder, share, answer_steps);
  num_copy(decoder->d_hidden_state, pair->states.hidden_state->items, states_size);
  num_copy(decoder->d_cell_state, pair->states.cell_state->items, states_size);
  const struct lstm_way_back way = {.d_last_states = &pair->states};
  lstm_internal_cell_go_back(pair->encoder, &way);
}

/**
 * Check the examples of a training, and make room for the longest question and the longest answer.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct lstm_example *examples
 *   The questions and their answers, or NULL.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE, LSTM_NO_PROBABILITY, or LSTM_NO_MEMORY.
 */
static enum lstm_status prepare_examples(struct lstm_pair *pair, const struct lstm_example *examples, size_t example_count) {
  const struct lstm_example_form form = {.input_size = pair->encoder->shape.input_size, .output_size = pair->decoder->options.output_size, .output = LSTM_OUTPUT_CLASS, .is_answer_inside = false};
  enum lstm_status status = lstm_internal_examples_check(&form, examples, example_count);
  if (status != LSTM_OK) {
    return status;
  }
  struct lstm_longest longest = lstm_internal_examples_find_longest(examples, example_count);
  return lstm_internal_pair_reserve(pair, longest.input_steps, longest.expected_steps);
}

/**
 * Run every question and its right answer, and calculate the mean of their losses with its
 * gradient.
 *
 * @param struct lstm_pair *pair
 *   The pair, with room for all of them. Its gradient is written.
 * @param const struct lstm_example *examples
 *   The questions and their answers, which are checked.
 * @param size_t example_count
 *   How many there are.
 * @param double *loss_out
 *   Receives the mean loss, which may not be finite.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_RESULT_NOT_FINITE.
 */
static enum lstm_status learn_examples(struct lstm_pair *pair, const struct lstm_example *examples, size_t example_count, double *loss_out) {
  double share = 1.0 / (double)example_count;
  double loss_sum = 0.0;
  lstm_internal_cell_clear_gradient(pair->encoder);
  lstm_internal_model_clear_gradient(pair->decoder);
  for (size_t i = 0; i < example_count; i++) {
    enum lstm_status status = run_example(pair, &examples[i]);
    if (status != LSTM_OK) {
      return status;
    }
    size_t answer_steps = examples[i].expected->row_count;
    loss_sum += lstm_internal_model_compare(pair->decoder, examples[i].expected);
    go_back(pair, share / (double)answer_steps, answer_steps);
  }
  *loss_out = loss_sum * share;
  return LSTM_OK;
}

/**
 * Take one step against the gradient of a pair, each half with its own learning rate.
 *
 * @param struct lstm_pair *pair
 *   The pair, with the gradient of the loss.
 * @param double loss
 *   The loss.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_RESULT_NOT_FINITE. No weight has changed then.
 */
static enum lstm_status take_step(struct lstm_pair *pair, double loss) {
  struct parameter_block blocks[LSTM_PAIR_BLOCKS];
  size_t block_count = lstm_pair_list_parameters(pair, blocks, LSTM_PAIR_BLOCKS);
  enum lstm_status status = lstm_internal_update_prepare(loss, pair->decoder->options.gradient_limit, blocks, block_count);
  if (status != LSTM_OK) {
    return status;
  }

  // The blocks of the encoder come first. Both halves are looked at before the first one changes.
  const struct parameter_block *decoder_blocks = &blocks[LSTM_CELL_BLOCKS];
  double decoder_rate = pair->decoder->options.learning_rate;
  if (!lstm_internal_update_is_finite(pair->encoder_rate, blocks, LSTM_CELL_BLOCKS) || !lstm_internal_update_is_finite(decoder_rate, decoder_blocks, LSTM_MODEL_BLOCKS)) {
    return LSTM_RESULT_NOT_FINITE;
  }
  lstm_internal_update_run(pair->encoder_rate, blocks, LSTM_CELL_BLOCKS);
  lstm_internal_update_run(decoder_rate, decoder_blocks, LSTM_MODEL_BLOCKS);
  return LSTM_OK;
}

/**
 * Check some examples, and calculate the mean of their losses with its gradient.
 *
 * @param struct lstm_pair *pair
 *   The pair, or NULL. Its gradient is written.
 * @param const struct lstm_example *examples
 *   The questions and their answers, or NULL.
 * @param size_t example_count
 *   How many there are.
 * @param double *loss_out
 *   Receives the mean loss, which may not be finite.
 *
 * @return enum lstm_status
 *   LSTM_OK, or the refusal.
 */
static enum lstm_status compute_mean_gradient(struct lstm_pair *pair, const struct lstm_example *examples, size_t example_count, double *loss_out) {
  if (pair == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = prepare_examples(pair, examples, example_count);
  return (status == LSTM_OK) ? learn_examples(pair, examples, example_count, loss_out) : status;
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_compute_gradient(struct lstm_pair *pair, const struct lstm_example *example, double *loss_out) {
  double loss = 0.0;
  enum lstm_status status = compute_mean_gradient(pair, example, 1, &loss);
  if (status != LSTM_OK) {
    return status;
  }
  struct parameter_block blocks[LSTM_PAIR_BLOCKS];
  size_t block_count = lstm_pair_list_parameters(pair, blocks, LSTM_PAIR_BLOCKS);
  status = lstm_internal_update_prepare(loss, PARAMETER_NO_LIMIT, blocks, block_count);
  if (status == LSTM_OK && loss_out != NULL) {
    *loss_out = loss;
  }
  return status;
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_train(struct lstm_pair *pair, const struct lstm_example *examples, size_t example_count, double *loss_out) {
  if (pair == NULL || pair->decoder->options.gradient_limit == 0.0) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pair->encoder_rate == 0.0 && pair->decoder->options.learning_rate == 0.0) {
    return LSTM_BAD_ARGUMENT;
  }
  double loss = 0.0;
  enum lstm_status status = compute_mean_gradient(pair, examples, example_count, &loss);
  if (status == LSTM_OK) {
    status = take_step(pair, loss);
  }
  if (status == LSTM_OK && loss_out != NULL) {
    *loss_out = loss;
  }
  return status;
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_measure(struct lstm_pair *pair, const struct lstm_example *examples, size_t example_count, struct lstm_measure *measure_out) {
  if (pair == NULL || measure_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = prepare_examples(pair, examples, example_count);
  size_t right_count = 0;
  double loss_sum = 0.0;
  for (size_t i = 0; i < example_count && status == LSTM_OK; i++) {
    status = run_example(pair, &examples[i]);
    if (status == LSTM_OK) {
      loss_sum += lstm_internal_model_compare(pair->decoder, examples[i].expected);
      right_count += lstm_internal_model_count_right(pair->decoder, examples[i].expected);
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
  measure_out->right_share = (double)right_count / (double)row_count;
  return LSTM_OK;
}

/**
 * Let the decoder write the steps of an answer. Each one reads the likeliest class of the one
 * before.
 *
 * @param struct lstm_pair *pair
 *   The pair, after read_question(), with room for one step.
 * @param struct matrix *answer
 *   The answer, whose rows are written.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_RESULT_NOT_FINITE.
 */
static enum lstm_status write_answer(struct lstm_pair *pair, struct matrix *answer) {
  size_t class_count = answer->column_count;
  const struct matrix read = {.items = pair->read_classes, .row_count = 1, .column_count = class_count};
  num_clear(pair->read_classes, class_count);
  for (size_t step = 0; step < answer->row_count; step++) {
    enum lstm_status status = lstm_internal_model_run(pair->decoder, &read, &pair->states, &pair->states);
    if (status != LSTM_OK) {
      return status;
    }
    size_t likeliest = lstm_internal_output_find_class(pair->decoder->outputs, class_count);
    double *written_row = matrix_get_row(answer, step);
    num_copy(pair->decoder->outputs, written_row, class_count);
    num_clear(pair->read_classes, class_count);
    pair->read_classes[likeliest] = 1.0;
  }
  return LSTM_OK;
}

/**
 * Check a question, make room for it, and let the encoder read it.
 *
 * @param struct lstm_pair *pair
 *   The pair. It has room for one step of an answer afterwards.
 * @param const struct matrix *question
 *   The question, or NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE, LSTM_RESULT_NOT_FINITE, or LSTM_NO_MEMORY.
 */
static enum lstm_status take_question(struct lstm_pair *pair, const struct matrix *question) {
  enum lstm_status status = lstm_internal_check_input(question, pair->encoder->shape.input_size);
  if (status != LSTM_OK) {
    return status;
  }
  status = lstm_internal_pair_reserve(pair, question->row_count, 1);
  return (status == LSTM_OK) ? read_question(pair, question) : status;
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_predict(struct lstm_pair *pair, size_t step_count, const struct matrix *question, struct matrix **answer_out) {
  if (answer_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  *answer_out = NULL;
  if (pair == NULL || step_count == 0) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = take_question(pair, question);
  if (status != LSTM_OK) {
    return status;
  }
  struct matrix *answer = matrix_create(step_count, pair->decoder->options.output_size);
  if (answer == NULL) {
    return LSTM_NO_MEMORY;
  }
  status = write_answer(pair, answer);
  if (status != LSTM_OK) {
    matrix_destroy(&answer);
    return status;
  }
  *answer_out = answer;
  return LSTM_OK;
}
