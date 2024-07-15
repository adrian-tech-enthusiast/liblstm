#include <stdio.h>
#include <stdlib.h>
#include "../include/lstm.h"

/**
 * Main controller function.
 *
 * @param int argc
 *   The number of arguments passed by the user in the command line.
 * @param array argv
 *   Array of char, the arguments names.
 *
 * @return int
 *   The constant that represent the exit status.
 */
int main(int argc, char const *argv[]) {
  // Create a single LSTM cell object.
  int units = 1;
  int input_size = 3;
  int output_size = 3;
  int hidden_size = 2;
  int cell_state_size = 2;
  long double learning_rate = 0.00001;
  struct LSTMCell *cell = lstm_cell_create(units, input_size, output_size, cell_state_size, hidden_size, learning_rate);
  // Preparte the input set.
  struct vector **x = vector_create_multiple(units);
  // First input is {1, 0, 0}
  x[0] = vector_create(input_size);
  vector_setl(x[0], 0, 1);
  vector_setl(x[0], 1, 0);
  vector_setl(x[0], 2, 0);
  // Prepare the output set.
  struct vector **y = vector_create_multiple(units);
  // First input is {0, 1, 0}
  y[0] = vector_create(input_size);
  vector_setl(y[0], 0, 0);
  vector_setl(y[0], 1, 1);
  vector_setl(y[0], 2, 0);
  // Set the Inital Cell State values: {1, 0}.
  struct vector *h_prev = vector_create(hidden_size);
  vector_setl(h_prev, 0, 1);
  vector_setl(h_prev, 1, 0);
  // Set the Inital Hidden State values: {0, 0}.
  struct vector *c_prev = vector_create(cell_state_size);
  vector_setl(c_prev, 0, 0);
  vector_setl(c_prev, 1, 0);
  // Set initial state values.
  lstm_cell_init(cell, h_prev, c_prev);
  // Train the LSTM Cell.
  struct LSTMCellTrainingResult *training_result = lstm_cell_train(cell, x, y);
  if (training_result != NULL) {
    printf("For Single Batch :\n");
    printf("Loss       = %.10Lf\n", training_result->loss);
    printf("Perplexity = %.10Lf\n", training_result->perplexity);
    printf("Accuracy   = %.10Lf\n", training_result->accuracy);
  }
  // Print the LSTM cell.
  char *lstm_serialized = lstm_serialize(cell);
  if (lstm_serialized != NULL) {
    printf("---------------------------------\n");
    printf("%s\n", lstm_serialized);
    printf("---------------------------------\n");
    free(lstm_serialized);
  }
  // Release memory.
  lstm_cell_destroy(cell);
  lstm_cell_training_result_destroy(training_result);
  vector_destroy_multiple(x, units);
  vector_destroy_multiple(y, units);
  vector_destroy(h_prev);
  vector_destroy(c_prev);
  // Return success response.
  return 0;
}
