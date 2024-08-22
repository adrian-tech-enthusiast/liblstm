#include <stdio.h>
#include <stdlib.h>
#include "../include/lstm.h"

/**
 * Creates and configures an LSTM cell object with predefined parameters.
 *
 * @return struct LSTMCell*
 *   Returns a pointer to the newly created and configured LSTM cell object.
 */
static struct LSTMCell *create_and_configure_lstm_cell() {
  // Define parameters for the LSTM cell.
  int units = 2;
  int input_size = 3;
  int output_size = 3;
  int hidden_size = 2;
  int cell_state_size = 2;
  long double learning_rate = 0.00001;
  // Create and configure the LSTM cell object with the defined parameters.
  return lstm_cell_create(units, input_size, output_size, cell_state_size, hidden_size, learning_rate);
}

/**
 * Tests the training of an LSTM cell.
 *
 * @param struct LSTMCell *cell
 *   Pointer to the LSTM cell to be trained.
 */
static void test_lstm_training(struct LSTMCell *cell) {
  // Prepare the input set.
  struct vector **x = vector_create_multiple(cell->units);
  for (size_t i = 0; i < cell->units; i++) {
    // First input is {1, 0, 0}
    x[i] = vector_create(cell->input_size);
    vector_setl(x[i], 0, 1);
    vector_setl(x[i], 1, 0);
    vector_setl(x[i], 2, 0);
  }
  // Prepare the output set.
  struct vector **y = vector_create_multiple(cell->units);
  for (size_t i = 0; i < cell->units; i++) {
    // First output is {0, 1, 0}
    y[i] = vector_create(cell->input_size);
    vector_setl(y[i], 0, 0);
    vector_setl(y[i], 1, 1);
    vector_setl(y[i], 2, 0);
  }
  // Set the Initial Hidden State values: {1, 0}
  struct vector *h_prev = vector_create(cell->hidden_size);
  vector_setl(h_prev, 0, 1);
  vector_setl(h_prev, 1, 0);
  // Set the Initial Cell State values: {0, 0}
  struct vector *c_prev = vector_create(cell->cell_state_size);
  vector_setl(c_prev, 0, 0);
  vector_setl(c_prev, 1, 0);
  // Initialize the cell state.
  lstm_cell_init(cell, h_prev, c_prev);
  // Train the LSTM Cell.
  int epochs = 10;
  for (int i = 0; i < epochs; i++) {
    struct LSTMCellTrainingResult *training_result = lstm_cell_train(cell, x, y);
    if (training_result != NULL) {
      printf("---------------------------------------\n");
      printf("Batch or epoch #%d:\n", (i + 1));
      printf("Loss       = %.10Lf\n", training_result->loss);
      printf("Perplexity = %.10Lf\n", training_result->perplexity);
      printf("Accuracy   = %.10Lf\n", training_result->accuracy);
      printf("---------------------------------------\n\n");
    }
    lstm_cell_training_result_destroy(training_result);
  }
  // Release memory.
  vector_destroy_multiple(x, cell->units);
  vector_destroy_multiple(y, cell->units);
  vector_destroy(h_prev);
  vector_destroy(c_prev);
}

/**
 * Serializes the LSTM cell to a JSON string.
 *
 * @param struct LSTMCell *cell
 *   Pointer to the LSTM cell to be serialized.
 *
 * @return char*
 *   JSON string representing the serialized LSTM cell, or NULL if serialization fails.
 */
static char *test_lstm_serialize(struct LSTMCell *cell) {
  // Serialize the LSTM cell.
  char *lstm_serialized = lstm_serialize(cell);
  if (lstm_serialized == NULL) {
    printf("---------------------- [LSMT Cell Serialized - Failed] ----------------------\n");
    return NULL;
  }
  printf("---------------------- [LSMT Cell Serialized] ----------------------\n");
  printf("%s\n", lstm_serialized);
  printf("---------------------- [LSMT Cell Serialized] ----------------------\n");
  return lstm_serialized;
}

/**
 * Unserializes the LSTM cell from a JSON string.
 *
 * @param char *lstm_serialized
 *   JSON string of the serialized LSTM cell.
 * @return struct LSTMCell*
 *   Pointer to the unserialized LSTM cell, or NULL if unserialization fails.
 */
static struct LSTMCell *test_lstm_unserialize(char *lstm_serialized) {
  // Unserialize the JSON string.
  struct LSTMCell *cell_unserialized = lstm_unserialize(lstm_serialized);
  if (cell_unserialized == NULL) {
    printf("---------------------- [LSMT Cell Unserialized - Failed] ----------------------\n");
    return NULL;
  }
  printf("---------------------- [LSMT Cell Unserialized] ----------------------\n");
  lstm_cell_print(cell_unserialized);
  printf("---------------------- [LSMT Cell Unserialized] ----------------------\n");
  return cell_unserialized;
}

/**
 * Tests the full serialization and unserialization process of an LSTM cell.
 *
 * @param struct LSTMCell *cell
 *   Pointer to the LSTM cell to be serialized and then unserialized.
 */
static void test_lstm_serialization(struct LSTMCell *cell) {
  // Print the current state of the LSMT cell.
  printf("---------------------- [LSMT Cell Current State] ----------------------\n");
  lstm_cell_print(cell);
  printf("---------------------- [LSMT Cell Current State] ----------------------\n");
  // Serialize the LSTM cell.
  char *lstm_serialized = test_lstm_serialize(cell);
  if (lstm_serialized == NULL) {
    return;
  }
  // Unserialize the JSON string.
  struct LSTMCell *cell_unserialized = test_lstm_unserialize(lstm_serialized);
  if (cell_unserialized == NULL) {
    free(lstm_serialized);
    return;
  }
  // Free memory.
  free(lstm_serialized);
  lstm_cell_destroy(cell_unserialized);
}

/**
 * Main function to control the flow of the program.
 *
 * @param int argc
 *   The number of command-line arguments.
 * @param char const *argv[]
 *   Array of command-line argument strings.
 *
 * @return int
 *   Returns 0 on successful execution, or a non-zero value if an error occurs.
 */
int main2(int argc, char const *argv[]) {
  // Create and configure the LSTM cell.
  struct LSTMCell *cell = create_and_configure_lstm_cell();
  // Test LSTM training.
  test_lstm_training(cell);
  // Test LSTM serialization.
  test_lstm_serialization(cell);
  // Clean up and release allocated memory for the LSTM cell.
  lstm_cell_destroy(cell);
  // Return success status.
  return EXIT_SUCCESS;
}
