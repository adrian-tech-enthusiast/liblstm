#include <stdio.h>
#include "../include/lstm.h"

/**
 * Print one matrix of weights with its bias.
 *
 * @param const char *name
 *   What they belong to.
 * @param const struct matrix *weights
 *   The weights.
 * @param const struct vector *bias
 *   The bias.
 */
static void lstm_dense_print(const char *name, const struct matrix *weights, const struct vector *bias) {
  printf("------------- %s -------------\n", name);
  printf("- Weights:\n");
  matrix_print(weights);
  printf("- Bias:\n");
  vector_print(bias);
  printf("\n");
}

/** {@inheritdoc} */
void lstm_cell_print(const struct lstm_cell *cell) {
  if (cell == NULL) {
    return;
  }

  // The sizes and the settings.
  printf("LSTM Cell:\n");
  printf("- Units: [%d]\n", cell->units);
  printf("- Input Size: [%d]\n", cell->input_size);
  printf("- Output Size: [%d]\n", cell->output_size);
  printf("- States Size: [%d]\n", cell->states_size);
  printf("- Output Kind: [%d]\n", (int)cell->output_kind);
  printf("- Learning Rate: [%.13f]\n", cell->learning_rate);

  // The weights and biases.
  const struct lstm_cell_trainable_params *params = cell->params;
  lstm_dense_print("Forget Gate", params->w_f, params->b_f);
  lstm_dense_print("Input Gate", params->w_i, params->b_i);
  lstm_dense_print("Candidate Gate", params->w_c, params->b_c);
  lstm_dense_print("Output Gate", params->w_o, params->b_o);
  lstm_dense_print("Cell Output", params->w_y, params->b_y);
}
