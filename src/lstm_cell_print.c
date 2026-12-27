/**
 * @file lstm_cell_print.c
 * @brief Prints a cell for a reader: its sizes and settings, and then its five layers.
 */

#include <stdio.h>
#include "lstm_cell_parameters.h"

/**
 * What the layers are called on the screen, in the order of lstm_internal_parameters_layer().
 */
static const char *const layer_titles[LSTM_LAYER_COUNT] = {"Forget Gate", "Input Gate", "Candidate Gate", "Output Gate", "Cell Output"};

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
  printf("\n");
}

/** {@inheritdoc} */
void lstm_cell_print(const struct lstm_cell *cell) {
  if (cell == NULL) {
    return;
  }
  printf("LSTM Cell:\n");
  printf("- Units: [%d]\n", cell->units);
  printf("- Input Size: [%d]\n", cell->input_size);
  printf("- Output Size: [%d]\n", cell->output_size);
  printf("- States Size: [%d]\n", cell->states_size);
  printf("- Output Kind: [%d]\n", (int)cell->output_kind);
  printf("- Learning Rate: [%.13f]\n", cell->learning_rate);
  for (int i = 0; i < LSTM_LAYER_COUNT; i++) {
    struct lstm_layer layer = lstm_internal_parameters_layer(cell->params, i);
    layer_print(layer_titles[i], layer);
  }
}
