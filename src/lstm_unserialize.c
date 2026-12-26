#include <json.h>
#include <matrixmath_serializer.h>
#include "../include/lstm.h"
#include "lstm_cell_internal.h"
#include "lstm_output.h"

/**
 * Extracts properties from a JSON object and creates an lstm_cell instance.
 *
 * This function retrieves various properties required to initialize an lstm_cell
 * from a JSON object. These properties include units, input_size, output_size,
 * states_size, output_kind and learning_rate. If any of these properties but output_kind
 * is missing or cannot be retrieved, the function returns NULL.
 *
 * @param struct json *json_cell
 *   Pointer to the JSON object containing the lstm_cell properties.
 *
 * @return struct lstm_cell*
 *   Returns a pointer to the created lstm_cell object, or NULL if extraction failed.
 */
static struct lstm_cell *lstm_unserialize_properties(struct json *json_cell) {
  // Check for valid input parameter.
  if (json_cell == NULL) {
    return NULL;
  }
  // Extract "units" property from the JSON Object.
  void *number = json_get_number(json_cell, "units");
  if (number == NULL) {
    return NULL;
  }
  int units = json_number_value_to_int(number);
  // Extract "input_size" property from the JSON Object.
  number = json_get_number(json_cell, "input_size");
  if (number == NULL) {
    return NULL;
  }
  int input_size = json_number_value_to_int(number);
  // Extract "output_size" property from the JSON Object.
  number = json_get_number(json_cell, "output_size");
  if (number == NULL) {
    return NULL;
  }
  int output_size = json_number_value_to_int(number);
  // Extract "states_size" property from the JSON Object.
  number = json_get_number(json_cell, "states_size");
  if (number == NULL) {
    return NULL;
  }
  int states_size = json_number_value_to_int(number);
  // Extract "output_kind" property from the JSON Object. A text without it is a cell of numbers.
  number = json_get_number(json_cell, "output_kind");
  int output_kind = LSTM_OUTPUT_NUMBER;
  if (number != NULL) {
    output_kind = json_number_value_to_int(number);
  }
  if (lstm_output_is_known((enum lstm_output)output_kind) == 0) {
    return NULL;
  }
  // Extract "learning_rate" property from the JSON Object.
  number = json_get_number_string(json_cell, "learning_rate");
  if (number == NULL) {
    return NULL;
  }
  double learning_rate = (double)json_number_string_value_to_long_double(number);
  // Create the LSTM cell instance with the extracted properties and zero weights, for the stored values to load over.
  struct lstm_cell *cell = lstm_cell_create_zeros(units, input_size, output_size, states_size, learning_rate);
  if (cell == NULL) {
    return NULL;
  }
  // Set the kind of output.
  cell->output_kind = (enum lstm_output)output_kind;
  // Returns the lstm_cell object.
  return cell;
}

/**
 * Extracts trainable parameters from a JSON object and sets them in the lstm_cell object.
 *
 * @param struct json *json_cell
 *   Pointer to the JSON object containing the trainable parameters.
 * @param struct lstm_cell *cell
 *   Pointer to the lstm_cell structure where the parameters will be set.
 *
 * @return int
 *   Returns 0 if successful, otherwise 1 if an error occurred.
 */
static int lstm_unserialize_trainable_params(struct json *json_cell, struct lstm_cell *cell) {
  // Check for valid input parameters.
  if (json_cell == NULL || cell == NULL) {
    return 1;
  }
  // Extract the trainable parameters JSON object.
  struct json *json_params = json_get_object(json_cell, "lstm_cell_trainable_params");
  if (json_params == NULL) {
    return 1;
  }
  // Get the list of Cell trainable parameters.
  struct lstm_cell_trainable_params *params = cell->params;
  if (params == NULL) {
    return 1;
  }
  // Unserialize each trainable parameter and check for errors.
  if (matrix_set_from_json_object(params->w_f, "w_f", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_f, "b_f", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_i, "w_i", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_i, "b_i", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_c, "w_c", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_c, "b_c", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_o, "w_o", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_o, "b_o", json_params) == 1) {
    return 1;
  }
  if (matrix_set_from_json_object(params->w_y, "w_y", json_params) == 1) {
    return 1;
  }
  if (vector_set_from_json_object(params->b_y, "b_y", json_params) == 1) {
    return 1;
  }
  // Return a success response.
  return 0;
}

/**
 * Converts a JSON object into an lstm_cell object.
 *
 * This function extracts properties and trainable parameters from the JSON object
 * and initializes a new lstm_cell object using this data.
 *
 * @param struct json *json_cell
 *   Pointer to the JSON object representing the lstm_cell.
 *
 * @return struct lstm_cell*
 *   Returns a pointer to the newly created lstm_cell object, or NULL if the conversion failed.
 */
static struct lstm_cell *convert_json_object_to_lstm_cell(struct json *json_cell) {
  // Check for valid input parameters.
  if (json_cell == NULL) {
    return NULL;
  }
  // Unserialize lstm_cell properties.
  struct lstm_cell *cell = lstm_unserialize_properties(json_cell);
  if (cell == NULL) {
    return NULL;
  }
  // Unserialize trainable parameters for the LSTM cell.
  if (lstm_unserialize_trainable_params(json_cell, cell) == 1) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  // Successfully created lstm_cell object.
  return cell;
}

/** {@inheritdoc} */
struct lstm_cell *lstm_unserialize(char *data) {
  // Decode the JSON string into a JSON object.
  struct json *json_object = json_decode(data);
  if (json_object == NULL) {
    return NULL;
  }
  // Get the parent LSTM cell JSON object.
  struct json *json_cell = json_get_object(json_object, "lstm_cell");
  if (json_cell == NULL) {
    return NULL;
  }
  // Convert the JSON object to an lstm_cell object.
  struct lstm_cell *cell = convert_json_object_to_lstm_cell(json_cell);
  // Free memory allocated for JSON object.
  json_destroy(json_object);
  // Return the unserialized lstm_cell object.
  return cell;
}
