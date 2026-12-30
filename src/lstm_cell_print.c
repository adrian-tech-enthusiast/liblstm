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
 * @file lstm_cell_print.c
 * @brief Prints a cell for a reader: its sizes and settings, and then its five layers.
 */

#include <stdio.h>
#include "lstm_cell.h"

/**
 * What the layers are called on the screen, each at its place of enum lstm_layer_index.
 */
static const char *const layer_titles[LSTM_LAYER_COUNT] = {
  [LSTM_FORGET_GATE] = "Forget Gate",
  [LSTM_INPUT_GATE] = "Input Gate",
  [LSTM_CANDIDATE] = "Candidate Gate",
  [LSTM_OUTPUT_GATE] = "Output Gate",
  [LSTM_CELL_OUTPUT] = "Cell Output",
};

/**
 * Print one layer.
 *
 * @param const char *title
 *   What it is called.
 * @param struct lstm_layer layer
 *   The layer.
 */
static void layer_print(const char *title, struct lstm_layer layer) {
  printf("------------- %s -------------\n", title);
  printf("- Weights:\n");
  matrix_print(layer.weights);
  printf("- Bias:\n");
  vector_print(layer.bias);
}

/** {@inheritdoc} */
void lstm_cell_print(const struct lstm_cell *cell) {
  if (lstm_internal_cell_is_missing(cell)) {
    return;
  }
  printf("LSTM Cell:\n");
  printf("- Input Size: [%d]\n", cell->input_size);
  printf("- Output Size: [%d]\n", cell->output_size);
  printf("- States Size: [%d]\n", cell->states_size);
  printf("- Output Kind: [%d]\n", (int)cell->output_kind);
  printf("- Learning Rate: [%.13f]\n", cell->learning_rate);
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    layer_print(layer_titles[i], cell->params->layers[i]);
  }
}
