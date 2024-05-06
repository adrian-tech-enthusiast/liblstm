#include <stdio.h>
#include <stdlib.h>
#include "../include/lstm.h"

/**
 * {@inheritdoc}
 */
void lstm_cell_print(struct LSTMCell *cell) {
  printf("LSTM Cell: \n");
  printf("- Input Size: [%d]\n", cell->input_size);
  printf("- Hidden Size: [%d]\n", cell->hidden_size);

  printf("------------- Forget Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(cell->w_f);
  printf("- Bias: \n");
  vector_print(cell->b_f);

  printf("------------- Input Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(cell->w_i);
  printf("- Bias: \n");
  vector_print(cell->b_i);

  printf("------------- Candidate Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(cell->w_c);
  printf("- Bias: \n");
  vector_print(cell->b_c);

  printf("------------- Output Gate ------------- \n");
  printf("- Weights: \n");
  matrix_print(cell->w_o);
  printf("- Bias: \n");
  vector_print(cell->b_o);
}
