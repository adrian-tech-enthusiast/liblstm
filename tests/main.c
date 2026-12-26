#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "task.h"
#include "lstm_cell_unit_tests.h"
#include "../include/lstm.h"

/**
 * File path for the task description file used in LSTM testing.
 */
const char *task_description_file = "tests/task-description.txt";

/**
 * Debug function to serialize and print the state of an LSTM cell.
 *
 * This function serializes the given LSTM cell's internal state into a
 * JSON-like format and prints it to the standard output. If serialization
 * fails, an error message is printed.
 *
 * @param struct lstm_cell *cell
 *   Pointer to the LSTM cell to be serialized and debugged.
 */
void debug_lstm(struct lstm_cell *cell) {
  // Serialize the LSTM cell's state.
  char *lstm_serialized = lstm_serialize(cell);
  if (lstm_serialized != NULL) {
    // Print the LSTM state.
    printf("%s\n", lstm_serialized);
    // Free memory allocated during serialization.
    free(lstm_serialized);
  } else {
    // If serialization fails, print an error message.
    fprintf(stderr, "Error: LSTM object serialization failed.\n");
  }
}

/**
 * Performs a single epoch of LSTM cell training and adjusts the learning rate if necessary.
 *
 * @param struct lstm_cell *cell
 *   The LSTM cell to be trained.
 * @param struct vector **inputs
 *   The array of input vectors for training.
 * @param struct vector **outputs
 *   The array of expected output vectors for training.
 * @param long double min_loss
 *   The minimum loss from the previous epoch for comparison.
 *
 * @return long double
 *   The current loss after the training step, or -1 if training fails.
 */
static long double lstm_cell_do_train(struct lstm_cell *cell, struct vector **inputs, struct vector **outputs, long double min_loss) {
  // Perform a training step.
  struct lstm_cell_training_result *training_result = lstm_cell_train(cell, inputs, outputs);
  // Check if the training result is valid.
  if (training_result == NULL) {
    fprintf(stderr, "Error: Training failed.\n");
    // Return -1 to indicate failure.
    return -1;
  }
  // Print the training results.
  lstm_cell_training_result_print(training_result);
  // Update the loss for the next iteration.
  long double current_loss = training_result->loss;
  // Check if the loss has stopped decreasing (i.e., current loss >= previous min_loss).
  if (current_loss >= min_loss) {
    // Reduce the learning rate by an order of magnitude.
    long double old_learning_rate = cell->learning_rate;
    cell->learning_rate /= 10.0;
    printf("Learning rate adjusted:\n");
    printf("- Old: %.13Lf\n", old_learning_rate);
    printf("- New: %.13Lf\n\n", cell->learning_rate);
    // Stop training if the learning rate is too small.
    if (cell->learning_rate <= 0.0000000001) {
      printf("Learning rate too small. Stopping training.\n\n");
      // Clean up.
      lstm_cell_training_result_destroy(training_result);
      // Return current loss.
      return current_loss;
    }
    // Clean up.
    lstm_cell_training_result_destroy(training_result);
    // Train one more time with the new learning rate.
    return min_loss;
  }
  // Clean up the training result.
  lstm_cell_training_result_destroy(training_result);
  // Return the current loss.
  return current_loss;
}

/**
 * Copy the rows of a dataset into one vector for each input and each output.
 *
 * @param struct data_row *current
 *   The dataset's first row.
 * @param struct vector **x
 *   Where the input vectors go.
 * @param struct vector **y
 *   Where the output vectors go.
 */
static void fill_training_vectors(struct data_row *current, struct vector **x, struct vector **y) {
  // Initialize index counters for input and output vectors.
  int inputs_i = 0;
  int outputs_j = 0;
  // Iterate over each row in the dataset to extract inputs and outputs.
  while (current != NULL) {
    // Set inputs by extracting from the current row's input data entries.
    struct data_entries *inputs = current->inputs;
    for (size_t i = 0; i < inputs->size; i++) {
      x[inputs_i] = vector_create(inputs->size);
      long double input_value = (long double)(*((int *)(inputs->entries[i]->data)));
      vector_fill(x[inputs_i], input_value);
      inputs_i++;
    }
    // Set outputs by extracting from the current row's output data entries.
    struct data_entries *outputs = current->outputs;
    for (size_t j = 0; j < outputs->size; j++) {
      y[outputs_j] = vector_create(outputs->size);
      long double output_value = (long double)(*((int *)(outputs->entries[j]->data)));
      vector_fill(y[outputs_j], output_value);
      outputs_j++;
    }
    // Move to the next row in the dataset.
    current = current->next;
  }
}

/**
 * Print the input and output vectors, for debugging purposes.
 *
 * @param struct vector **x
 *   The input vectors.
 * @param struct vector **y
 *   The output vectors.
 * @param int size_inputs
 *   The number of input vectors.
 */
static void print_training_vectors(struct vector **x, struct vector **y, int size_inputs) {
  printf("--------------------- Begin Inputs - Outputs Vectors ------------------\n");
  for (size_t k = 0; k < size_inputs; k++) {
    printf("Input: ");
    vector_print(x[k]);
    printf(" - Output: ");
    vector_print(y[k]);
    printf("\n");
  }
  printf("--------------------- End Inputs - Outputs Vectors ------------------\n\n");
}

/**
 * Tests the training of an LSTM cell.
 *
 * This function sets up input and output vectors from a dataset,
 * initializes the LSTM cell, and trains it over a specified number of epochs.
 *
 * @param struct lstm_cell *cell
 *   Pointer to the LSTM cell to be trained.
 * @param struct dataset *data
 *   Pointer to the dataset containing training data.
 * @param int epochs
 *   Number of epochs(training phases) the network goes through.
 */
static void test_lstm_training(struct lstm_cell *cell, struct dataset *data, int epochs) {
  // Get the reference to the first row in the dataset.
  struct data_row *current = data->iterator;
  // Calculate the size of the input and output vectors based on the dataset.
  int size_inputs = current->inputs->size * data->size;
  int size_outputs = current->outputs->size * data->size;
  // Create arrays to hold input and output vectors.
  struct vector **x = vector_create_multiple(size_inputs);
  struct vector **y = vector_create_multiple(size_outputs);
  fill_training_vectors(current, x, y);
  print_training_vectors(x, y, size_inputs);
  // Seed the random number generator for LSTM cell initialization.
  time_t now = time(NULL);
  srand((unsigned int)now);
  // Initialize the LSTM cell with the initial hidden and cell states.
  lstm_cell_init(cell);
  // Initialize the previous loss to a high value.
  long double min_loss = 100;
  // Train the LSTM cell for the specified number of epochs.
  for (int i = 0; i < epochs; i++) {
    // Train the LSTM cell and obtain the training result.
    long double current_loss = lstm_cell_do_train(cell, x, y, min_loss);
    // If training should stop based on the returned loss.
    if (current_loss == -1) {
      fprintf(stderr, "Error: Training failed at epoch %d.\n", i + 1);
      break;
    }
    // Check if training should stop.
    if (current_loss > min_loss) {
      printf("Stopping training at epoch %d due to no improvement.\n", i + 1);
      printf("- Previous Loss: %.13Lf.\n", min_loss);
      printf("- Current Loss:  %.13Lf.\n\n", current_loss);
      break;
    }
    // Update min loss.
    min_loss = current_loss;
  }
  // Clean up memory used for input and output vectors.
  for (size_t l = 0; l < size_inputs; l++) {
    x[l] = NULL;
    y[l] = NULL;
  }
  free(x);
  free(y);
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
int main(int argc, char const *argv[]) {
  // Run the unit tests for the LSTM cell before the training task.
  if (run_lstm_cell_unit_tests() != EXIT_SUCCESS) {
    return EXIT_FAILURE;
  }
  // Attempt to describe the task used to test the LSTM implementation.
  if (task_describe(task_description_file) != EXIT_SUCCESS) {
    // Return failure status if the task description could not be read.
    return EXIT_FAILURE;
  }
  // Generate the train dataset for the task with 1000 sequences.
  struct dataset *train_data = task_dataset(1000);
  if (train_data == NULL) {
    // Return failure if dataset generation fails.
    fprintf(stderr, "Error: Failed to generate the raw dataset.\n");
    return EXIT_FAILURE;
  }
  // Print the raw dataset with integer entries.
  dataset_print(train_data, &data_entry_print_int);
  // LSTM cell configuration parameters.
  int units = 50;
  int input_size = 1;
  int output_size = 1;
  int states_size = 5;
  long double learning_rate = 0.00001;
  // Create and configure the LSTM cell with the specified parameters.
  struct lstm_cell *cell = lstm_cell_create(units, input_size, output_size, states_size, learning_rate);
  if (cell == NULL) {
    // Clean up datasets and return failure if LSTM cell creation fails.
    fprintf(stderr, "Error: Failed to create the LSTM cell.\n");
    dataset_destroy(train_data);
    return EXIT_FAILURE;
  }
  // Test the LSTM training with the created dataset over 1000 epochs.
  int epochs = 10000;
  test_lstm_training(cell, train_data, epochs);
  // Debug the final state of the LSTM cell.
  debug_lstm(cell);
  // Clean up memory for the dataset and LSTM cell to prevent memory leaks.
  dataset_destroy(train_data);
  lstm_cell_destroy(cell);
  // Return success status.
  return EXIT_SUCCESS;
}
