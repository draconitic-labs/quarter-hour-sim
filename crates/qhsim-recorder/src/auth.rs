//! RSA-PSS request signing (same scheme as the Harvest bot).
//! Kalshi: sign `timestamp_ms + METHOD + path` (path includes `/trade-api/v2`, excludes
//! host and query) with RSA-PSS SHA-256, MGF1(SHA-256), digest-length salt.
//!
//! The recorder uses a read-only market-data key. Nothing here can place an order: this
//! crate has no order endpoint at all.

use std::{fmt, path::Path};

use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use rsa::{
    pkcs1::DecodeRsaPrivateKey,
    pkcs8::DecodePrivateKey,
    pss::{Signature, SigningKey},
    signature::{RandomizedSigner, SignatureEncoding},
    RsaPrivateKey,
};
use sha2::Sha256;

/// Signed headers for one request. Never logged or formatted.
pub struct AuthHeaders {
    pub key_id: String,
    pub timestamp_ms: String,
    pub signature: String,
}

pub struct Signer {
    key_id: String,
    private_key: RsaPrivateKey,
}

impl fmt::Debug for Signer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Signer([REDACTED])")
    }
}

impl Signer {
    /// Reads the key id from a JSON file (`{"key_id": …}`) and the PEM file. Errors name
    /// the path, never the contents.
    pub fn load(key_id_json: &Path, private_key_pem: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(key_id_json).map_err(|error| format!("cannot read key id {}: {error}", key_id_json.display()))?;
        let value: serde_json::Value = serde_json::from_str(&text).map_err(|_| format!("key id file is not JSON: {}", key_id_json.display()))?;
        let key_id = value["key_id"].as_str().unwrap_or_default().trim().to_owned();
        if key_id.is_empty() {
            return Err(format!("key id file has no key_id: {}", key_id_json.display()));
        }
        let pem = std::fs::read_to_string(private_key_pem).map_err(|error| format!("cannot read private key {}: {error}", private_key_pem.display()))?;
        let private_key = RsaPrivateKey::from_pkcs8_pem(&pem)
            .or_else(|_| RsaPrivateKey::from_pkcs1_pem(&pem))
            .map_err(|_| format!("private key is not a valid RSA PEM: {}", private_key_pem.display()))?;
        Ok(Self { key_id, private_key })
    }

    pub fn sign(&self, timestamp_ms: &str, method: &str, path: &str) -> AuthHeaders {
        let path = path.split('?').next().unwrap_or(path);
        let message = format!("{timestamp_ms}{}{path}", method.to_ascii_uppercase());
        let signing_key = SigningKey::<Sha256>::new(self.private_key.clone());
        let signature: Signature = signing_key.sign_with_rng(&mut rsa::rand_core::OsRng, message.as_bytes());
        AuthHeaders { key_id: self.key_id.clone(), timestamp_ms: timestamp_ms.to_owned(), signature: BASE64.encode(signature.to_bytes()) }
    }
}
