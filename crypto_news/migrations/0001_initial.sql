CREATE EXTENSION IF NOT EXISTS vector;

-- A generated column needs an immutable function, and array_to_string is not declared as one.
CREATE FUNCTION article_search_text(title text, excerpt text, summary text, coins text[])
RETURNS tsvector LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
    SELECT setweight(to_tsvector('pg_catalog.english', title), 'A')
        || setweight(to_tsvector('pg_catalog.simple', array_to_string(coins, ' ')), 'B')
        || to_tsvector('pg_catalog.english', coalesce(summary, '') || ' ' || excerpt)
$$;

CREATE TABLE articles (
    id text PRIMARY KEY,
    url text NOT NULL,
    title text NOT NULL,
    source text NOT NULL,
    published_at timestamptz NOT NULL,
    excerpt text NOT NULL,
    summary text,
    sentiment text CHECK (sentiment IN ('bullish', 'neutral', 'bearish')),
    coins text[] NOT NULL DEFAULT '{}',
    embedding vector(384),
    search tsvector GENERATED ALWAYS AS
        (article_search_text(title, excerpt, summary, coins)) STORED
);
CREATE INDEX articles_published_at ON articles (published_at DESC);
CREATE INDEX articles_search ON articles USING gin (search);
CREATE INDEX articles_coins ON articles USING gin (coins);
-- No vector index: exact search is fast at this size and stays accurate with filters.

CREATE TABLE runs (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    finished_at timestamptz NOT NULL,
    report jsonb NOT NULL
);

CREATE TABLE conversations (
    id uuid PRIMARY KEY,
    updated_at timestamptz NOT NULL DEFAULT now(),
    questions integer NOT NULL,
    messages jsonb NOT NULL,
    articles jsonb NOT NULL
);

CREATE TABLE daily_questions (
    day date PRIMARY KEY,
    used integer NOT NULL
);
