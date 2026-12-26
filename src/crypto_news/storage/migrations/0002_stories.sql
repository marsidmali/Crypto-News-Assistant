-- Articles about the same event share the id of the first one.
ALTER TABLE articles ADD COLUMN story_id text;
CREATE INDEX articles_story ON articles (story_id);
