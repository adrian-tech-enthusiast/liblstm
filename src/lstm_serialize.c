#include <stdlib.h>
#include <json.h>
#include <matrixmath_serializer.h>
#include "../include/lstm.h"

/**
 * Serializes properties of an LSTM cell to a JSON object.
 *
 * This function serializes the properties of an lstm_cell structure and adds them as key-value
 * pairs to a provided JSON object.
 *
 * @param const struct lstm_cell *cell
 *   Pointer to the lstm_cell structure containing the properties to serialize.
 * @param struct json *json_cell
 *   Pointer to the JSON object where the serialized properties will be added.
 *
 * @return int
 *   Returns 0 if all properties were successfully serialized and added to the JSON object,
 *   otherwise returns 1 if any serialization or addition failed.
 */
static int lstm_serialize_properties(const struct lstm_cell *cell, struct json *json_cell) {
  // Validate input parameters.
  if (cell == NULL || json_cell == NULL) {
    return 1;
  }
  // Define JSON properties.
  struct json *properties[] = {
    json_object_number("units", cell->units),
    json_object_number("input_size", cell->input_size),
    json_object_number("output_size", cell->output_size),
    json_object_number("states_size", cell->states_size),
    json_object_number("output_kind", cell->output_kind),
    json_object_number_string("learning_rate", cell->learning_rate)
  };
  int size = sizeof(properties) / sizeof(properties[0]);
  // Add JSON properties to the JSON cell.
  if (json_push_multiple(json_cell, properties, size) == 1) {
    json_destroy_multiple(properties, size);
    return 1;
  }
  // Return success reponse.
  return 0;
}

/**
 * Serializes the trainable parameters of an LSTM cell to a JSON object.
 *
 * This function takes an lstm_cell structure and serializes its trainable parameters,
 * adding them as key-value pairs to a provided JSON object. Trainable parameters typically
 * include weights and biases that are updated during the training process of the LSTM model.
 *
 * @param const struct lstm_cell *cell
 *   Pointer to the lstm_cell structure containing the trainable parameters to serialize.
 *   The structure must be properly initialized and contain valid data.
 * @param struct json *json_cell
 *   Pointer to the JSON object where the serialized parameters will be added.
 *   This object should be pre-allocated and ready to receive the new key-value pairs.
 *
 * @return int
 *   Returns 0 if all trainable parameters were successfully serialized and added to the
 *   JSON object. Returns 1 if any serialization or addition failed, which can occur if
 *   memory allocation fails or if there is an issue with the JSON object.
 */
static int lstm_serialize_trainable_params(const struct lstm_cell *cell, struct json *json_cell) {
  // Validate input parameters.
  if (cell == NULL || json_cell == NULL) {
    return 1;
  }
  const struct lstm_cell_trainable_params *params = cell->params;
  if (params == NULL) {
    // Cell has not trainable params defined yet, stop here.
    return 0;
  }
  // Create the JSON object for the trainable parameters.
  struct json *json_params = json_object("lstm_cell_trainable_params", NULL);
  if (json_params == NULL) {
    return 1;
  }
  // Define JSON trainable parameters.
  struct json *trainable_params[] = {
    matrix_serialize_to_json_object("w_f", params->w_f),
    vector_serialize_to_json_object("b_f", params->b_f),
    matrix_serialize_to_json_object("w_i", params->w_i),
    vector_serialize_to_json_object("b_i", params->b_i),
    matrix_serialize_to_json_object("w_c", params->w_c),
    vector_serialize_to_json_object("b_c", params->b_c),
    matrix_serialize_to_json_object("w_o", params->w_o),
    vector_serialize_to_json_object("b_o", params->b_o),
    matrix_serialize_to_json_object("w_y", params->w_y),
    vector_serialize_to_json_object("b_y", params->b_y)
  };
  int size = sizeof(trainable_params) / sizeof(trainable_params[0]);
  // Add JSON trainable parameters to the JSON parameters object.
  if (json_push_multiple(json_params, trainable_params, size) == 1) {
    json_destroy_multiple(trainable_params, size);
    return 1;
  }
  // Add the JSON params object to the JSON cell.
  if (json_push(json_cell, json_params) != 0) {
    json_destroy(json_params);
    return 1;
  }
  // Return success reponse.
  return 0;
}

/**
 * Converts an lstm_cell object into a JSON object.
 *
 * This function combines the serialized properties and trainable parameters of an lstm_cell into a
 * single JSON object.
 *
 * @param const struct lstm_cell *cell
 *   A pointer to the lstm_cell structure to be converted into a JSON object.
 *
 * @return struct json*
 *   Returns the JSON object representing the lstm_cell. Returns NULL if any part of the
 *   conversion process fails.
 */
static struct json *convert_lstm_cell_to_json_object(const struct lstm_cell *cell) {
  // Validate input parameters.
  if (cell == NULL) {
    return NULL;
  }
  // Create the JSON object for the LSTM cell.
  struct json *json_cell = json_object("lstm_cell", NULL);
  if (json_cell == NULL) {
    return NULL;
  }
  // Serialize properties of the LSTM cell to the JSON object.
  if (lstm_serialize_properties(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Serialize trainable params of the LSTM cell to the JSON object.
  if (lstm_serialize_trainable_params(cell, json_cell) == 1) {
    json_destroy(json_cell);
    return NULL;
  }
  // Return the JSON cell representation.
  return json_cell;
}

/** {@inheritdoc} */
char *lstm_serialize(const struct lstm_cell *cell) {
  // Convert the lstm_cell object to a JSON object.
  struct json *json_cell = convert_lstm_cell_to_json_object(cell);
  if (json_cell == NULL) {
    return NULL;
  }
  // Encode the JSON object.
  char *data = json_encode(json_cell);
  // Free the memory.
  json_destroy(json_cell);
  // Return the serialized cell.
  return data;
}
