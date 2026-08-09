-- =============================================================================
-- DATABRICKS PRODUCTION — STEP B: UNITY CATALOG FUNCTIONS (governed agent tools)
-- =============================================================================
-- STATUS: Reference implementation. Run these statements in a Databricks SQL
-- editor or notebook against a Unity Catalog-enabled workspace.
--
-- PURPOSE
--     Replace the local create_ticket()/check_ticket_status() Python functions
--     (src/06_conversation/dialogue_manager.py) with governed, catalog-registered
--     functions the Mosaic AI Agent can call as tools. Because these are Unity
--     Catalog objects, every call automatically carries UC's permissions model,
--     audit logging, and lineage tracking -- the same governance already applied
--     to the Bronze/Silver/Gold tables extends to the agent's actions, instead of
--     access control being reimplemented in application code.
--
-- HOW IT WORKS
--     CREATE FUNCTION registers a callable unit with typed parameters and a
--     COMMENT on each parameter -- those comments are what the LLM reads to
--     decide when and how to call the tool, so they matter as much as normal
--     docstrings would in Python.

CREATE OR REPLACE FUNCTION lakehouse.tools.create_ticket(
  description STRING COMMENT 'A description of the issue the user is reporting',
  priority STRING COMMENT 'Ticket priority: P1 (critical) through P4 (low)'
)
RETURNS STRING
LANGUAGE PYTHON
COMMENT 'Creates a new IT support ticket and returns its ticket ID, priority, and status.'
AS $$
    import uuid
    ticket_id = f"T-{uuid.uuid4().hex[:6].upper()}"
    # In production: INSERT INTO lakehouse.gold.tickets VALUES (...)
    return f"Created ticket {ticket_id}, priority {priority}, status Open"
$$;

CREATE OR REPLACE FUNCTION lakehouse.tools.check_ticket_status(
  ticket_id STRING COMMENT 'The ticket ID to look up, e.g. T-1003'
)
RETURNS STRING
LANGUAGE SQL
COMMENT 'Looks up the current status, priority, and description of an existing ticket.'
RETURN (
  SELECT CONCAT('Ticket ', ticket_id, ' is ', status, ' (priority ', priority, ') - ', description)
  FROM lakehouse.gold.tickets
  WHERE lakehouse.gold.tickets.ticket_id = check_ticket_status.ticket_id
);

-- Grant execute permission to the group the agent's service principal belongs to.
GRANT EXECUTE ON FUNCTION lakehouse.tools.create_ticket TO `rag-assistant-service-principal`;
GRANT EXECUTE ON FUNCTION lakehouse.tools.check_ticket_status TO `rag-assistant-service-principal`;
