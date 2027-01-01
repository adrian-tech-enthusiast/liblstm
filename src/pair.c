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
 * @file pair.c
 * @brief The life of a pair: a cell that reads, and a model that starts from its last states and
 *   writes.
 */

#include <allocator.h>
#include <num.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_model.h"
#include "../include/lstm_pair.h"
#include "pair.h"

/**
 * Give the options that the decoder of a pair has.
 *
 * @param const struct lstm_pair_options *options
 *   The options of the pair.
 *
 * @return struct lstm_model_options
 *   The options of a model that reads classes and gives classes.
 */
static struct lstm_model_options find_decoder_options(const struct lstm_pair_options *options) {
  const struct lstm_model_options decoder_options = {
    .input_size = options->class_count,
    .states_size = options->states_size,
    .output_size = options->class_count,
    .output = LSTM_OUTPUT_CLASS,
    .learning_rate = options->learning_rates.decoder,
    .gradient_limit = options->gradient_limit,
  };
  return decoder_options;
}

/**
 * Create the two halves of a pair, and the states that go between them.
 *
 * @param struct lstm_pair *pair
 *   The pair, which has nothing yet. It can be destroyed also after a failure.
 * @param const struct lstm_pair_options *options
 *   The options.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, or LSTM_NO_MEMORY.
 */
static enum lstm_status create_parts(struct lstm_pair *pair, const struct lstm_pair_options *options) {
  const struct lstm_cell_shape encoder_shape = {.input_size = options->input_size, .states_size = options->states_size};
  const struct lstm_model_options decoder_options = find_decoder_options(options);
  enum lstm_status status = lstm_internal_cell_create_zeros(&encoder_shape, &pair->encoder);
  if (status == LSTM_OK) {
    status = lstm_internal_model_create_zeros(&decoder_options, &pair->decoder);
  }
  if (status != LSTM_OK) {
    return status;
  }
  pair->states.hidden_state = vector_create(options->states_size);
  pair->states.cell_state = vector_create(options->states_size);
  return (pair->states.hidden_state == NULL || pair->states.cell_state == NULL) ? LSTM_NO_MEMORY : LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_pair_create_zeros(const struct lstm_pair_options *options, struct lstm_pair **pair_out) {
  *pair_out = NULL;
  if (options == NULL || !num_is_finite_non_negative(options->learning_rates.encoder)) {
    return LSTM_BAD_ARGUMENT;
  }
  struct lstm_pair *pair = allocator_allocate_zeroed(1, sizeof(*pair));
  if (pair == NULL) {
    return LSTM_NO_MEMORY;
  }
  pair->encoder_rate = options->learning_rates.encoder;
  enum lstm_status status = create_parts(pair, options);
  if (status != LSTM_OK) {
    lstm_pair_destroy(&pair);
    return status;
  }
  *pair_out = pair;
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_create(const struct lstm_pair_options *options, prng_uniform_function uniform, void *context, struct lstm_pair **pair_out) {
  if (pair_out == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  *pair_out = NULL;
  if (uniform == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = lstm_internal_pair_create_zeros(options, pair_out);
  if (status != LSTM_OK) {
    return status;
  }
  status = lstm_internal_cell_draw((*pair_out)->encoder, uniform, context);
  if (status == LSTM_OK) {
    status = lstm_internal_model_draw((*pair_out)->decoder, uniform, context);
  }
  if (status != LSTM_OK) {
    lstm_pair_destroy(pair_out);
  }
  return status;
}

/** {@inheritdoc} */
void lstm_pair_destroy(struct lstm_pair **pair) {
  if (pair == NULL || *pair == NULL) {
    return;
  }
  lstm_cell_destroy(&(*pair)->encoder);
  lstm_model_destroy(&(*pair)->decoder);
  vector_destroy(&(*pair)->states.hidden_state);
  vector_destroy(&(*pair)->states.cell_state);
  allocator_free((*pair)->read_classes);
  allocator_free(*pair);
  *pair = NULL;
}

/** {@inheritdoc} */
struct lstm_pair_options lstm_pair_options(const struct lstm_pair *pair) {
  struct lstm_pair_options options = {.input_size = 0};
  if (pair == NULL) {
    return options;
  }
  const struct lstm_model_options decoder_options = lstm_model_options(pair->decoder);
  options.input_size = lstm_cell_shape(pair->encoder).input_size;
  options.states_size = decoder_options.states_size;
  options.class_count = decoder_options.output_size;
  options.learning_rates.encoder = pair->encoder_rate;
  options.learning_rates.decoder = decoder_options.learning_rate;
  options.gradient_limit = decoder_options.gradient_limit;
  return options;
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_set_learning_rates(struct lstm_pair *pair, const struct lstm_pair_rates *rates) {
  if (pair == NULL || rates == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  if (!num_is_finite_non_negative(rates->encoder) || !num_is_finite_non_negative(rates->decoder)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (rates->encoder == 0.0 && rates->decoder == 0.0) {
    return LSTM_BAD_ARGUMENT;
  }
  pair->encoder_rate = rates->encoder;
  pair->decoder->options.learning_rate = rates->decoder;
  return LSTM_OK;
}

/** {@inheritdoc} */
enum lstm_status lstm_internal_pair_reserve(struct lstm_pair *pair, size_t question_steps, size_t answer_steps) {
  enum lstm_status status = lstm_internal_cell_reserve(pair->encoder, question_steps);
  if (status == LSTM_OK) {
    status = lstm_internal_model_reserve(pair->decoder, answer_steps);
  }
  if (status != LSTM_OK || answer_steps <= pair->step_capacity) {
    return status;
  }
  double *read_classes = allocator_allocate_double_table(answer_steps, pair->decoder->options.input_size);
  if (read_classes == NULL) {
    return LSTM_NO_MEMORY;
  }
  allocator_free(pair->read_classes);
  pair->read_classes = read_classes;
  pair->step_capacity = answer_steps;
  return LSTM_OK;
}

/**
 * Add the parameters of a pair to a list. The cell of the decoder is called "decoder", and its
 * output layer "output".
 *
 * @param struct parameter_collector *collector
 *   The list.
 * @param void *context
 *   The pair.
 */
static void collect_parameters(struct parameter_collector *collector, void *context) {
  struct lstm_pair *pair = context;
  struct parameter_part encoder = parameter_begin_part(collector, "encoder");
  encoder.count = lstm_cell_list_parameters(pair->encoder, encoder.blocks, encoder.room);
  parameter_end_part(collector, &encoder);
  struct parameter_part decoder = parameter_begin_part(collector, "decoder");
  decoder.count = lstm_cell_list_parameters(pair->decoder->cell, decoder.blocks, decoder.room);
  parameter_end_part(collector, &decoder);
  struct parameter_part output = parameter_begin_part(collector, "output");
  output.count = lstm_internal_layer_list_parameters(&pair->decoder->output_layer, output.blocks, output.room);
  parameter_end_part(collector, &output);
}

/** {@inheritdoc} */
size_t lstm_pair_list_parameters(struct lstm_pair *pair, struct parameter_block *blocks_out, size_t room) {
  return (pair == NULL) ? 0 : parameter_fill_list(collect_parameters, pair, blocks_out, room);
}
