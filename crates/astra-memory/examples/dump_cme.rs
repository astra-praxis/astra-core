//! Throwaway diagnostic: decrypt and dump CME memory + summary contents
//! from the host app's database using the local memory key.
//! Usage: cargo run --features sqlite --example dump_cme -- <db-path> <key-path>

use astra_memory::crypto::PayloadCipher;
use rusqlite::Connection;

fn main() {
    let db_path = std::env::args().nth(1).expect("db path");
    let key_path = std::env::args().nth(2).expect("key path");
    let key = std::fs::read(&key_path).expect("read key");
    let cipher = PayloadCipher::new(&key).expect("cipher");
    let conn = Connection::open_with_flags(&db_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .expect("open db");

    println!("=== cme_memories ===");
    let mut stmt = conn
        .prepare(
            "SELECT id, kind, COALESCE(project_id,'global'),
                    datetime(created_at/1000,'unixepoch'), content_nonce, content_enc
             FROM cme_memories ORDER BY created_at",
        )
        .unwrap();
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Vec<u8>>(4)?,
                r.get::<_, Vec<u8>>(5)?,
            ))
        })
        .unwrap();
    for row in rows {
        let (id, kind, scope, ts, nonce, enc) = row.unwrap();
        let plain = match cipher.decrypt(&nonce, &enc) {
            Ok(p) => String::from_utf8_lossy(&p).to_string(),
            Err(e) => format!("<decrypt failed: {e}>"),
        };
        println!("--- [{kind}] scope={scope} at={ts} id={id}\n{plain}\n");
    }

    println!("=== cme_session_summaries ===");
    let mut stmt = conn
        .prepare(
            "SELECT thread_id, covered_until, datetime(updated_at/1000,'unixepoch'),
                    payload_nonce, payload_enc
             FROM cme_session_summaries",
        )
        .unwrap();
    let rows = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Vec<u8>>(3)?,
                r.get::<_, Vec<u8>>(4)?,
            ))
        })
        .unwrap();
    for row in rows {
        let (thread, cursor, ts, nonce, enc) = row.unwrap();
        let plain = match cipher.decrypt(&nonce, &enc) {
            Ok(p) => String::from_utf8_lossy(&p).to_string(),
            Err(e) => format!("<decrypt failed: {e}>"),
        };
        println!("--- thread={thread} cursor={cursor:?} at={ts}\n{plain}\n");
    }
}
