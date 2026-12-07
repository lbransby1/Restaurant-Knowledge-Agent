# Lab 2: Multimodal ingestion

Two pipelines share one vision call. Each reads JSON, sends an image to Claude, and writes the caption back into the JSON. Both write to `data/processed/`.

## Overview

```mermaid
flowchart LR
    subgraph Inputs["data/raw/lab2/"]
        R[Recipes.json]
        RV[Synthetic-User-Reviews.json]
        IMG[(synthetic_recipe_images/<br/>recipe{id}.png)]
        URL[(Remote image URLs)]
    end

    subgraph Pipeline1["caption-recipes"]
        P1[caption_recipes]
    end

    subgraph Pipeline2["caption-reviews"]
        P2[caption_reviews]
    end

    LLM{{"Claude vision model<br/>chat_with_image()"}}

    OUT1[augmented_food_recipe.json<br/>+ image_description]
    OUT2[augmented_user_review.json<br/>+ image_captions]
    FAIL1[*.failures.json]
    FAIL2[*.failures.json]

    R --> P1
    IMG --> P1
    P1 -->|image bytes + dish name| LLM
    LLM -->|caption| P1
    P1 --> OUT1
    P1 -.->|missing or failed| FAIL1

    RV --> P2
    URL -->|fetch_image, retry + backoff| P2
    P2 -->|image bytes + review text| LLM
    LLM -->|caption| P2
    P2 --> OUT2
    P2 -.->|download or model error| FAIL2
```

## Recipe captioning (`caption_recipes`)

```mermaid
sequenceDiagram
    autonumber
    participant CLI as __main__ caption-recipes
    participant CAP as captioning.caption_recipes
    participant FS as images/recipe{id}.png
    participant LLM as Claude (chat_with_image)
    participant OUT as augmented_food_recipe.json

    CLI->>CAP: recipes_path, images_dir, output_path, limit
    CAP->>CAP: load Recipes.json
    loop each recipe
        CAP->>FS: read recipe{id}.png
        alt image missing
            CAP->>CAP: record in failures
        else image found
            CAP->>CAP: recipe_caption_prompt(name)
            CAP->>LLM: system + prompt + image bytes
            LLM-->>CAP: caption text
            CAP->>CAP: strip, set image_description
        end
    end
    CAP->>OUT: write atomically (temp file + rename)
    CAP-->>CLI: CaptionReport (succeeded, failed)
```

## Review captioning (`caption_reviews`)

```mermaid
sequenceDiagram
    autonumber
    participant CLI as __main__ caption-reviews
    participant CAP as captioning.caption_reviews
    participant WEB as Image host
    participant LLM as Claude (chat_with_image)
    participant OUT as augmented_user_review.json

    CLI->>CAP: reviews_path, output_path, limit
    CAP->>CAP: load reviews
    loop each review
        CAP->>CAP: _review_image_urls(review)<br/>parse "images" string with ast.literal_eval
        CAP->>CAP: review_text = title + newline + text
        loop each image URL
            CAP->>WEB: fetch_image(url), up to 3 tries, exponential backoff
            alt download fails
                CAP->>CAP: record URL in failures
            else download ok
                CAP->>LLM: review_caption_prompt(review_text) + image bytes
                LLM-->>CAP: caption
                CAP->>CAP: append to image_captions
            end
        end
    end
    CAP->>OUT: write atomically
    CAP-->>CLI: CaptionReport
```

## Image handling

- **Recipe images** are local PNG files, read from disk. The file name comes from the recipe `id`.
- **Review images** are remote URLs. The `images` field is a string that holds a Python list, so it is parsed with `ast.literal_eval`.
- The media type (PNG, JPEG, GIF, or WebP) is detected from the file's first bytes, not from the file extension.
- Each request sends the image as a base64 `image` block, followed by a `text` block with the prompt.

## Failure handling

- One bad recipe or review does not stop the batch.
- Each failure is recorded with its ID or URL in a `*.failures.json` file next to the output.
- Every input record is still written to the output JSON. A failed item simply has no `image_description` or `image_captions` value. The write uses a temp file and a rename, so a crash never leaves a half-written file.
