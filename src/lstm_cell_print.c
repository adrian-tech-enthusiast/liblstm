#include <stdio.h>
#include <stdlib.h>
#include "../include/lstm.h"

/**
 * {@inheritdoc}
 */
void lstm_cell_print(struct LSTMCell *cell) {
  printf("LSTM Cell: \n");
  printf("- Units: [%d]\n", cell->units);
  printf("- Input Size: [%d]\n", cell->input_size);
  printf("- Output Size: [%d]\n", cell->output_size);
  printf("- Hidden Size: [%d]\n", cell->hidden_size);
  printf("- Cell State Size: [%d]\n", cell->cell_state_size);
  printf("- Offset: [%d]\n", cell->offset);
  printf("- Learning Rate: [%.13Lf]\n", cell->learning_rate);
  printf("- Min: [%.13Lf]\n", cell->min);
  printf("- Max: [%.13Lf]\n", cell->max);

  // Print the cell trainable parameters.
  struct LSTMCellTrainableParams *params = cell->params;

  printf("------------- Forget Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_f);
  printf("- Bias: \n");
  vector_print(params->b_f);
  printf("\n");

  printf("------------- Input Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_i);
  printf("- Bias: \n");
  vector_print(params->b_i);
  printf("\n");

  printf("------------- Candidate Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_c);
  printf("- Bias: \n");
  vector_print(params->b_c);
  printf("\n");

  printf("------------- Output Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_o);
  printf("- Bias: \n");
  vector_print(params->b_o);
  printf("\n");

  printf("------------- Cell Output ------------- \n");
  printf("- Weights: \n");
  matrix_print(params->w_y);
  printf("- Bias: \n");
  vector_print(params->b_y);
  printf("\n");
}
