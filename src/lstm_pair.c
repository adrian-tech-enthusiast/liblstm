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
 * @file lstm_pair.c
 * @brief The encoder-decoder: one model reads a question, and another one starts from its last
 *   states and writes the answer. The two learn together, and nothing but the two states goes
 *   between them.
 */

#include <limits.h>
#include <allocator.h>
#include <num.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_forward.h"
#include "lstm_cell_parameters.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_pair.h"
#include "lstm_sequence.h"
#include "lstm_update.h"

/** {@inheritdoc} */
int lstm_internal_pair_check_options(const struct lstm_model_options *encoder, const struct lstm_model_options *decoder) {
  if (encoder == NULL || decoder == NULL) {
    return lstm_internal_refuse("A new pair needs the options of both models.");
  }

  // Each model alone comes first, so that the rules between the two compare numbers that are
  // allowed.
  if (lstm_internal_model_check_options(encoder) != 0 || lstm_internal_model_check_options(decoder) != 0) {
    return 1;
  }
  if (encoder->states_size != decoder->states_size) {
    return lstm_internal_refuse("The two models of a pair need the same states_size: the decoder starts from the encoder's states.");
  }
  if (encoder->gradient_limit != decoder->gradient_limit) {
    return lstm_internal_refuse("The two models of a pair need the same gradient_limit: it holds for both together.");
  }
  if (decoder->output != LSTM_OUTPUT_CLASS || decoder->input_size != decoder->output_size) {
    return lstm_internal_refuse("The decoder of a pair gives classes and reads them again, so it needs as many inputs as outputs.");
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_pair* lstm_internal_pair_join(struct lstm_model *encoder, struct lstm_model *decoder) {
  struct lstm_pair *pair = allocator_allocate(1, sizeof(*pair));
  struct vector *class_input = vector_create(decoder->cell->input_size);
  if (pair == NULL || class_input == NULL) {
    lstm_internal_log_refusal("There is no memory for a pair.");
    allocator_free(pair);
    vector_destroy(class_input);
    lstm_model_destroy(encoder);
    lstm_model_destroy(decoder);
    return NULL;
  }
  pair->encoder = encoder;
  pair->decoder = decoder;
  pair->class_input = class_input;
  return pair;
}

/**
 * Draw the first weights of both models, the encoder's before the decoder's.
 *
 * @param struct lstm_pair *pair
 *   The pair, whose weights are zero.
 * @param vector_uniform_function uniform
 *   The caller's generator, which isn't NULL.
 * @param void *state
 *   The caller's state for the generator.
 *
 * @return int
 *   0 on success; otherwise 1, when the generator gives a number outside of [0, 1), and the reason
 *   is logged.
 */
static int draw_models(struct lstm_pair *pair, vector_uniform_function uniform, void *state) {
  if (lstm_internal_parameters_draw(pair->encoder->cell->params, uniform, state) != 0) {
    return 1;
  }
  return lstm_internal_parameters_draw(pair->decoder->cell->params, uniform, state);
}

/** {@inheritdoc} */
struct lstm_pair* lstm_pair_create(const struct lstm_model_options *encoder_options, const struct lstm_model_options *decoder_options, vector_uniform_function uniform, void *state) {
  if (uniform == NULL) {
    lstm_internal_log_refusal("A new pair needs a generator for its weights.");
    return NULL;
  }
  if (lstm_internal_pair_check_options(encoder_options, decoder_options) != 0) {
    return NULL;
  }

  // Both models are there before the generator draws the first number. One that isn't has said why.
  struct lstm_model *encoder = lstm_internal_model_create_zeros(encoder_options);
  if (encoder == NULL) {
    return NULL;
  }
  struct lstm_model *decoder = lstm_internal_model_create_zeros(decoder_options);
  if (decoder == NULL) {
    lstm_model_destroy(encoder);
    return NULL;
  }
  struct lstm_pair *pair = lstm_internal_pair_join(encoder, decoder);
  if (pair == NULL) {
    return NULL;
  }
  if (draw_models(pair, uniform, state) != 0) {
    lstm_pair_destroy(pair);
    return NULL;
  }
  return pair;
}

/** {@inheritdoc} */
void lstm_pair_destroy(struct lstm_pair *pair) {
  if (pair == NULL) {
    return;
  }

  // These do nothing for NULL.
  lstm_model_destroy(pair->encoder);
  lstm_model_destroy(pair->decoder);
  vector_destroy(pair->class_input);
  allocator_free(pair);
}

/** {@inheritdoc} */
const struct lstm_model* lstm_pair_get_encoder(const struct lstm_pair *pair) {
  if (pair == NULL) {
    lstm_internal_log_refusal("There is no pair that has an encoder.");
    return NULL;
  }
  return pair->encoder;
}

/** {@inheritdoc} */
const struct lstm_model* lstm_pair_get_decoder(const struct lstm_pair *pair) {
  if (pair == NULL) {
    lstm_internal_log_refusal("There is no pair that has a decoder.");
    return NULL;
  }
  return pair->decoder;
}

/** {@inheritdoc} */
int lstm_pair_set_learning_rates(struct lstm_pair *pair, double encoder_rate, double decoder_rate) {
  if (pair == NULL) {
    return lstm_internal_refuse("There is no pair whose learning rates could change.");
  }

  // Both are looked at before the first one changes.
  if (!num_is_finite_non_negative(encoder_rate) || !num_is_finite_non_negative(decoder_rate)) {
    return lstm_internal_refuse(LSTM_LEARNING_RATE_REASON);
  }
  pair->encoder->cell->learning_rate = encoder_rate;
  pair->decoder->cell->learning_rate = decoder_rate;
  return 0;
}

/**
 * Set the decoder's next input to zeros.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 */
static void clear_class_input(struct lstm_pair *pair) {
  num_fill(0.0, pair->class_input->items, (size_t)pair->class_input->count);
}

/**
 * Run a question through the encoder, and let the decoder start from its last states.
 *
 * @param struct lstm_pair *pair
 *   The pair, whose models have room for their sequences.
 * @param const struct matrix *input
 *   The question, which is checked.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
static int read_question(struct lstm_pair *pair, const struct matrix *input) {
  const struct lstm_cell *encoder = pair->encoder->cell;
  if (lstm_internal_sequence_run(pair->encoder->cell, input) != 0) {
    return 1;
  }
  const struct lstm_cell_step *last = encoder->steps[input->rows - 1];
  struct lstm_cell_step *first = pair->decoder->cell->steps[0];
  size_t count = (size_t)encoder->states_size;
  num_copy(last->hidden_state_after->items, first->hidden_state_before->items, count);
  num_copy(last->cell_state_after->items, first->cell_state_before->items, count);
  clear_class_input(pair);
  return 0;
}

/**
 * Let the decoder write the right answer to the question that the encoder has read, and compare
 * each step with it.
 *
 * @param struct lstm_pair *pair
 *   The pair, after read_question().
 * @param const struct matrix *expected
 *   The right answer, which is checked.
 * @param double *loss_out
 *   Where the loss is written, the mean over the steps of the answer.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
static int write_right_answer(struct lstm_pair *pair, const struct matrix *expected, double *loss_out) {
  struct lstm_cell *decoder = pair->decoder->cell;
  double loss_sum = 0.0;

  // The decoder reads the expected row of the step before, whatever it has said itself.
  const double *read = pair->class_input->items;
  for (int step = 0; step < expected->rows; step++) {
    lstm_internal_cell_take_input(decoder, step, read);
    if (lstm_internal_cell_run_step(decoder, step) != 0) {
      return 1;
    }
    read = lstm_internal_sequence_row(expected, step);
    loss_sum += lstm_internal_cell_compare_step(decoder, step, read);
  }
  decoder->step_count = expected->rows;
  *loss_out = loss_sum / expected->rows;
  return 0;
}

/**
 * Add the gradient of the answer's loss to those of both models: back through the decoder, and from
 * its first states through the encoder.
 *
 * @param struct lstm_pair *pair
 *   The pair, after write_right_answer().
 * @param double share
 *   The sequence's share of the update: 1 divided by the number of sequences.
 */
static void add_gradients(struct lstm_pair *pair, double share) {
  struct lstm_cell *encoder = pair->encoder->cell;
  struct lstm_cell *decoder = pair->decoder->cell;
  lstm_internal_cell_add_gradients(decoder, share / decoder->step_count);
  lstm_internal_cell_add_gradients_before(encoder, decoder);
}

/**
 * Make room in both models.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param int read_count
 *   How many steps the longest question has.
 * @param int written_count
 *   How many steps the longest answer has.
 *
 * @return int
 *   0 on success; otherwise 1, when the memory is missing, and the reason is logged.
 */
static int reserve_steps(struct lstm_pair *pair, int read_count, int written_count) {
  if (lstm_internal_cell_reserve_steps(pair->encoder->cell, read_count) != 0) {
    return 1;
  }
  return lstm_internal_cell_reserve_steps(pair->decoder->cell, written_count);
}

/**
 * Check the sequences of an update, and make room for the longest question and the longest answer.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct lstm_batch *batch
 *   The questions and their answers.
 *
 * @return int
 *   0 when the pair can learn from them; otherwise 1, and the reason is logged.
 */
static int prepare_batch(struct lstm_pair *pair, const struct lstm_batch *batch) {
  const struct lstm_cell *encoder = pair->encoder->cell;
  const struct lstm_cell *decoder = pair->decoder->cell;
  if (lstm_internal_batch_check_lists(batch) != 0) {
    return 1;
  }
  for (size_t i = 0; i < batch->count; i++) {
    if (lstm_internal_sequence_check_input(encoder, batch->inputs[i]) != 0) {
      return 1;
    }
    if (lstm_internal_sequence_check_expected(decoder, batch->expected[i], INT_MAX) != 0) {
      return 1;
    }
  }
  int most_read = lstm_internal_sequence_find_most_rows(batch->inputs, batch->count);
  int most_written = lstm_internal_sequence_find_most_rows(batch->expected, batch->count);
  return reserve_steps(pair, most_read, most_written);
}

/**
 * Run every question and its right answer, and compute the mean of their losses with its gradient.
 *
 * @param struct lstm_pair *pair
 *   The pair, with room for the sequences. The gradients of both models are written.
 * @param const struct lstm_batch *batch
 *   The questions and their answers, which are checked.
 * @param double *loss_out
 *   Where the mean loss is written, on success only.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number, and the reason is logged.
 */
static int learn_batch(struct lstm_pair *pair, const struct lstm_batch *batch, double *loss_out) {
  lstm_internal_parameters_clear(pair->encoder->cell->gradients);
  lstm_internal_parameters_clear(pair->decoder->cell->gradients);
  double share = 1.0 / (double)batch->count;
  double loss_sum = 0.0;
  for (size_t i = 0; i < batch->count; i++) {
    double loss = 0.0;
    if (read_question(pair, batch->inputs[i]) != 0 || write_right_answer(pair, batch->expected[i], &loss) != 0) {
      return 1;
    }
    add_gradients(pair, share);
    loss_sum += loss;
  }
  *loss_out = loss_sum * share;
  return 0;
}

/** {@inheritdoc} */
int lstm_pair_train(struct lstm_pair *pair, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out) {
  if (pair == NULL) {
    return lstm_internal_refuse("There is no pair to train.");
  }
  struct lstm_batch batch = {.inputs = inputs, .expected = expected, .count = sequence_count};
  struct lstm_cell *const cells[] = {pair->encoder->cell, pair->decoder->cell};

  // Both models have the same limit.
  struct lstm_update update = {.cells = cells, .cell_count = 2, .gradient_limit = pair->encoder->gradient_limit, .loss = 0.0};
  if (prepare_batch(pair, &batch) != 0 || learn_batch(pair, &batch, &update.loss) != 0) {
    return 1;
  }
  return lstm_internal_update_run(&update, loss_out);
}

/**
 * Let the decoder write one step of its answer, and give it the likeliest class to read next.
 *
 * @param struct lstm_pair *pair
 *   The pair, after the step before.
 * @param int step
 *   The step, counted from 0.
 * @param struct matrix *answer
 *   The answer, whose row is written.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
static int write_step(struct lstm_pair *pair, int step, struct matrix *answer) {
  struct lstm_cell *decoder = pair->decoder->cell;
  lstm_internal_cell_take_input(decoder, step, pair->class_input->items);
  if (lstm_internal_cell_run_step(decoder, step) != 0) {
    return 1;
  }
  const struct vector *probabilities = decoder->steps[step]->output;
  lstm_internal_sequence_write_row(answer, step, probabilities);
  size_t likeliest = num_find_largest(probabilities->items, (size_t)probabilities->count);
  clear_class_input(pair);
  pair->class_input->items[likeliest] = 1.0;
  return 0;
}

/**
 * Read a question and write the answer to it.
 *
 * @param struct lstm_pair *pair
 *   The pair, with room for both.
 * @param const struct matrix *input
 *   The question, which is checked.
 * @param struct matrix *answer
 *   Where the answer is written, a row for each step.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number.
 */
static int answer_question(struct lstm_pair *pair, const struct matrix *input, struct matrix *answer) {
  if (read_question(pair, input) != 0) {
    return 1;
  }
  for (int step = 0; step < answer->rows; step++) {
    if (write_step(pair, step, answer) != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
struct matrix* lstm_pair_predict(struct lstm_pair *pair, const struct matrix *input, int step_count) {
  if (pair == NULL || step_count < 1) {
    lstm_internal_log_refusal("A prediction needs a pair, and at least one step for the answer.");
    return NULL;
  }
  if (lstm_internal_sequence_check_input(pair->encoder->cell, input) != 0 || reserve_steps(pair, input->rows, step_count) != 0) {
    return NULL;
  }
  struct matrix *answer = matrix_create(step_count, pair->decoder->cell->output_size);
  if (answer == NULL) {
    lstm_internal_log_refusal(LSTM_PREDICTION_MEMORY_REASON);
    return NULL;
  }
  if (answer_question(pair, input, answer) != 0) {
    matrix_destroy(answer);
    return NULL;
  }
  return answer;
}
