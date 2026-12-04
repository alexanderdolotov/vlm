# Model comparison

Written by `score.py --save`, best macro F1 first, with 95% intervals.

| Run | Crops | Accuracy | Macro F1 | Unreadable | Median s |
|---|---|---|---|---|---|
| `openrouter__google-gemini-3.8-flash__val__plain__up896` | 120 | 0.917 (0.863 to 0.960) | 0.915 (0.861 to 0.960) | 0 | 3.09 |
| `openrouter__openai-gpt-4o__val__plain__up896` | 120 | 0.842 (0.778 to 0.902) | 0.840 (0.764 to 0.895) | 0 | 1.45 |
| `hf__Salesforce-blip-itm-large-coco__val` | 120 | 0.767 (0.692 to 0.842) | 0.765 (0.691 to 0.831) | 0 | 0.29 |
| `hf__openai-clip-vit-large-patch14__val` | 120 | 0.767 (0.690 to 0.841) | 0.765 (0.679 to 0.834) | 0 | 0.04 |
| `ollama__gemma4-e2b-it-qat__val__plain__up896` | 120 | 0.667 (0.577 to 0.752) | 0.658 (0.571 to 0.734) | 0 | 0.16 |
| `ollama__llava-7b__val__plain__up896` | 120 | 0.625 (0.538 to 0.708) | 0.584 (0.516 to 0.638) | 0 | 0.79 |
| `hf__florence-community-Florence-2-large__val` | 120 | 0.442 (0.358 to 0.530) | 0.378 (0.308 to 0.438) | 0 | 1.17 |

## F1 by type

| Run | dent | scratch | crack | glass shatter | lamp broken | tire flat |
|---|---|---|---|---|---|---|
| `openrouter__google-gemini-3.8-flash__val__plain__up896` | 0.850 | 0.811 | 0.905 | 0.976 | 0.950 | 1.000 |
| `openrouter__openai-gpt-4o__val__plain__up896` | 0.791 | 0.739 | 0.850 | 1.000 | 0.687 | 0.974 |
| `hf__Salesforce-blip-itm-large-coco__val` | 0.605 | 0.636 | 0.783 | 1.000 | 0.621 | 0.947 |
| `hf__openai-clip-vit-large-patch14__val` | 0.571 | 0.647 | 0.621 | 0.889 | 0.889 | 0.974 |
| `ollama__gemma4-e2b-it-qat__val__plain__up896` | 0.571 | 0.732 | 0.476 | 0.851 | 0.462 | 0.857 |
| `ollama__llava-7b__val__plain__up896` | 0.429 | 0.625 | 0.612 | 0.889 | 0.000 | 0.947 |
| `hf__florence-community-Florence-2-large__val` | 0.380 | 0.000 | 0.400 | 0.870 | 0.000 | 0.621 |

## Confusion matrices

Rows are the true type, columns the prediction.

### `openrouter__google-gemini-3.8-flash__val__plain__up896`

|  | dent | scratch | crack | glass shatter | lamp broken | tire flat | invalid |
|---|---|---|---|---|---|---|---|
| dent | 17 | 1 | 1 | 1 | 0 | 0 | 0 |
| scratch | 2 | 15 | 2 | 0 | 1 | 0 | 0 |
| crack | 0 | 1 | 19 | 0 | 0 | 0 | 0 |
| glass shatter | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| lamp broken | 1 | 0 | 0 | 0 | 19 | 0 | 0 |
| tire flat | 0 | 0 | 0 | 0 | 0 | 20 | 0 |

### `openrouter__openai-gpt-4o__val__plain__up896`

|  | dent | scratch | crack | glass shatter | lamp broken | tire flat | invalid |
|---|---|---|---|---|---|---|---|
| dent | 17 | 3 | 0 | 0 | 0 | 0 | 0 |
| scratch | 2 | 17 | 0 | 0 | 1 | 0 | 0 |
| crack | 2 | 1 | 17 | 0 | 0 | 0 | 0 |
| glass shatter | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| lamp broken | 1 | 5 | 3 | 0 | 11 | 0 | 0 |
| tire flat | 1 | 0 | 0 | 0 | 0 | 19 | 0 |

### `hf__Salesforce-blip-itm-large-coco__val`

|  | dent | scratch | crack | glass shatter | lamp broken | tire flat | invalid |
|---|---|---|---|---|---|---|---|
| dent | 13 | 4 | 3 | 0 | 0 | 0 | 0 |
| scratch | 1 | 14 | 5 | 0 | 0 | 0 | 0 |
| crack | 0 | 2 | 18 | 0 | 0 | 0 | 0 |
| glass shatter | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| lamp broken | 7 | 4 | 0 | 0 | 9 | 0 | 0 |
| tire flat | 2 | 0 | 0 | 0 | 0 | 18 | 0 |

### `hf__openai-clip-vit-large-patch14__val`

|  | dent | scratch | crack | glass shatter | lamp broken | tire flat | invalid |
|---|---|---|---|---|---|---|---|
| dent | 8 | 1 | 10 | 1 | 0 | 0 | 0 |
| scratch | 0 | 11 | 9 | 0 | 0 | 0 | 0 |
| crack | 0 | 0 | 18 | 2 | 0 | 0 | 0 |
| glass shatter | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| lamp broken | 0 | 1 | 1 | 2 | 16 | 0 | 0 |
| tire flat | 0 | 1 | 0 | 0 | 0 | 19 | 0 |

### `ollama__gemma4-e2b-it-qat__val__plain__up896`

|  | dent | scratch | crack | glass shatter | lamp broken | tire flat | invalid |
|---|---|---|---|---|---|---|---|
| dent | 14 | 5 | 1 | 0 | 0 | 0 | 0 |
| scratch | 1 | 15 | 4 | 0 | 0 | 0 | 0 |
| crack | 9 | 1 | 10 | 0 | 0 | 0 | 0 |
| glass shatter | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| lamp broken | 1 | 0 | 6 | 7 | 6 | 0 | 0 |
| tire flat | 4 | 0 | 1 | 0 | 0 | 15 | 0 |

### `ollama__llava-7b__val__plain__up896`

|  | dent | scratch | crack | glass shatter | lamp broken | tire flat | invalid |
|---|---|---|---|---|---|---|---|
| dent | 12 | 1 | 7 | 0 | 0 | 0 | 0 |
| scratch | 6 | 10 | 4 | 0 | 0 | 0 | 0 |
| crack | 5 | 0 | 15 | 0 | 0 | 0 | 0 |
| glass shatter | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| lamp broken | 12 | 1 | 2 | 5 | 0 | 0 | 0 |
| tire flat | 1 | 0 | 1 | 0 | 0 | 18 | 0 |

### `hf__florence-community-Florence-2-large__val`

|  | dent | scratch | crack | glass shatter | lamp broken | tire flat | invalid |
|---|---|---|---|---|---|---|---|
| dent | 19 | 0 | 0 | 1 | 0 | 0 | 0 |
| scratch | 15 | 0 | 0 | 5 | 0 | 0 | 0 |
| crack | 15 | 0 | 5 | 0 | 0 | 0 | 0 |
| glass shatter | 0 | 0 | 0 | 20 | 0 | 0 | 0 |
| lamp broken | 20 | 0 | 0 | 0 | 0 | 0 | 0 |
| tire flat | 11 | 0 | 0 | 0 | 0 | 9 | 0 |
