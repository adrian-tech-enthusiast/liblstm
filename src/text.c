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
 * @file text.c
 * @brief A cell, a model and a pair as a text for a reader: the sizes and the options, and then the
 *   layers.
 */

#include <stdbool.h>
#include <stdio.h>
#include <matrixmath.h>
#include <str_number.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_model.h"
#include "../include/lstm_pair.h"
#include "model.h"
#include "pair.h"

/**
 * The titles of the layers of a cell, each at its place of enum lstm_step_part.
 */
static const char *const gate_titles[LSTM_GATE_COUNT] = {
  [LSTM_STEP_FORGET_GATE] = "Forget Gate",
  [LSTM_STEP_INPUT_GATE] = "Input Gate",
  [LSTM_STEP_CANDIDATE] = "Candidate",
  [LSTM_STEP_OUTPUT_GATE] = "Output Gate",
};

/**
 * The title of the output layer of a model or a pair.
 */
#define OUTPUT_TITLE "Output"

/**
 * Write the title, the weights and the bias of a layer.
 *
 * @param const char *title
 *   The title.
 * @param const struct lstm_layer *layer
 *   The layer.
 * @param FILE *stream
 *   The stream.
 *
 * @return bool
 *   True when the stream took all of it.
 */
static bool write_layer(const char *title, const struct lstm_layer *layer, FILE *stream) {
  const struct matrix weights = {.items = layer->weights, .row_count = layer->output_size, .column_count = layer->input_size};
  const struct vector bias = {.items = layer->bias, .count = layer->output_size};
  bool is_written = (fprintf(stream, "------------- %s -------------\n- Weights:\n", title) >= 0);
  is_written = is_written && matrix_write_text(&weights, stream) == MATRIX_OK && fprintf(stream, "\n- Bias:\n") >= 0;
  return is_written && vector_write_text(&bias, stream) == MATRIX_OK && fprintf(stream, "\n") >= 0;
}

/**
 * Write the four layers of a cell.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param FILE *stream
 *   The stream.
 *
 * @return bool
 *   True when the stream took all of it.
 */
static bool write_gates(const struct lstm_cell *cell, FILE *stream) {
  bool is_written = true;
  for (size_t gate = 0; gate < LSTM_GATE_COUNT && is_written; gate++) {
    const struct lstm_layer layer = lstm_internal_cell_find_gate(cell, gate);
    is_written = write_layer(gate_titles[gate], &layer, stream);
  }
  return is_written;
}

/** {@inheritdoc} */
enum lstm_status lstm_cell_write_text(const struct lstm_cell *cell, FILE *stream) {
  if (cell == NULL || stream == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  bool is_written = (fprintf(stream, "LSTM Cell:\n- Input Size: [%zu]\n- States Size: [%zu]\n", cell->shape.input_size, cell->shape.states_size) >= 0);
  return (is_written && write_gates(cell, stream)) ? LSTM_OK : LSTM_WRITE_FAILED;
}

/** {@inheritdoc} */
enum lstm_status lstm_model_write_text(const struct lstm_model *model, FILE *stream) {
  if (model == NULL || stream == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  const struct lstm_model_options *options = &model->options;
  char rate[STR_DOUBLE_TEXT_SIZE];
  str_write_short_double(options->learning_rate, rate);
  bool is_written = (fprintf(stream, "LSTM Model:\n- Input Size: [%zu]\n- Output Size: [%zu]\n", options->input_size, options->output_size) >= 0);
  is_written = is_written && fprintf(stream, "- States Size: [%zu]\n- Output Kind: [%d]\n", options->states_size, (int)options->output) >= 0;
  is_written = is_written && fprintf(stream, "- Learning Rate: [%s]\n", rate) >= 0;
  is_written = is_written && write_gates(model->cell, stream);
  const struct lstm_layer output_layer = lstm_internal_model_find_output(model);
  return (is_written && write_layer(OUTPUT_TITLE, &output_layer, stream)) ? LSTM_OK : LSTM_WRITE_FAILED;
}

/** {@inheritdoc} */
enum lstm_status lstm_pair_write_text(const struct lstm_pair *pair, FILE *stream) {
  if (pair == NULL || stream == NULL) {
    return LSTM_BAD_ARGUMENT;
  }
  const struct lstm_pair_options options = lstm_pair_options(pair);
  char encoder_rate[STR_DOUBLE_TEXT_SIZE];
  char decoder_rate[STR_DOUBLE_TEXT_SIZE];
  str_write_short_double(options.learning_rates.encoder, encoder_rate);
  str_write_short_double(options.learning_rates.decoder, decoder_rate);
  bool is_written = (fprintf(stream, "LSTM Pair:\n- Input Size: [%zu]\n- States Size: [%zu]\n", options.input_size, options.states_size) >= 0);
  is_written = is_written && fprintf(stream, "- Class Count: [%zu]\n- Encoder Learning Rate: [%s]\n", options.class_count, encoder_rate) >= 0;
  is_written = is_written && fprintf(stream, "- Decoder Learning Rate: [%s]\n", decoder_rate) >= 0;
  is_written = is_written && fprintf(stream, "============= Encoder =============\n") >= 0 && write_gates(pair->encoder, stream);
  is_written = is_written && fprintf(stream, "============= Decoder =============\n") >= 0 && write_gates(pair->decoder->cell, stream);
  const struct lstm_layer output_layer = lstm_internal_model_find_output(pair->decoder);
  return (is_written && write_layer(OUTPUT_TITLE, &output_layer, stream)) ? LSTM_OK : LSTM_WRITE_FAILED;
}
