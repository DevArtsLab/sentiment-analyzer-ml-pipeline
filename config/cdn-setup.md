# CDN Configuration Guide

This guide covers CDN setup for both **Akamai** and **AWS CloudFront**.

## Key CDN Concepts

### Cache Behaviors
- **Static Assets**: Long TTL (1 year), immutable content with versioned URLs
- **API Endpoints**: No caching, pass-through to origin
- **Model Files**: Medium TTL (7 days), version-keyed invalidation

### Cache Headers
```
# Static assets
Cache-Control: public, max-age=31536000, immutable

# API responses
Cache-Control: no-store, no-cache, must-revalidate
Surrogate-Control: no-store

# Model files
Cache-Control: public, max-age=604800
```

---

## Akamai Setup

### Prerequisites
1. Akamai account with Property Manager access
2. Akamai CLI installed: `brew install akamai`
3. API credentials configured

### Configuration Steps

```bash
# 1. Install Akamai CLI
brew install akamai

# 2. Configure credentials
akamai config

# 3. Create property from template
akamai property create ml-pipeline-demo \
  --contract ctr_YOUR_CONTRACT \
  --group grp_YOUR_GROUP \
  --product prd_Site_Accel

# 4. Apply rules from config
akamai property update ml-pipeline-demo \
  --rules config/akamai.json

# 5. Activate to staging
akamai property activate ml-pipeline-demo \
  --network staging

# 6. Test and activate to production
akamai property activate ml-pipeline-demo \
  --network production
```

### Akamai-Specific Features

| Feature | Purpose |
|---------|---------|
| **SureRoute** | Optimized routing for dynamic content |
| **Prefetch** | Predictive content loading |
| **EdgeWorkers** | Edge compute for custom logic |
| **Image Manager** | Automatic image optimization |

### Cache Invalidation

```bash
# Invalidate specific paths
akamai purge invalidate https://yourdomain.com/static/*

# Purge by CP code
akamai purge invalidate --cpcode 123456
```

---

## AWS CloudFront Setup

### Prerequisites
1. AWS account with CloudFront access
2. AWS CLI configured: `aws configure`
3. S3 bucket for static assets (optional)

### Configuration Steps

```bash
# 1. Create distribution from config
aws cloudfront create-distribution \
  --distribution-config file://config/cloudfront.json

# 2. Get distribution ID
DIST_ID=$(aws cloudfront list-distributions \
  --query "DistributionList.Items[?Comment=='ML Pipeline Demo CDN Distribution'].Id" \
  --output text)

# 3. Create cache invalidation
aws cloudfront create-invalidation \
  --distribution-id $DIST_ID \
  --paths "/static/*" "/api/*"
```

### CloudFront-Specific Features

| Feature | Purpose |
|---------|---------|
| **Lambda@Edge** | Custom logic at edge locations |
| **CloudFront Functions** | Lightweight request/response manipulation |
| **Origin Shield** | Additional caching layer |
| **Field-Level Encryption** | Encrypt sensitive data at edge |

---

## Comparison: Akamai vs CloudFront

| Aspect | Akamai | CloudFront |
|--------|--------|------------|
| **Edge Locations** | 4,000+ | 400+ |
| **Pricing** | Enterprise contracts | Pay-as-you-go |
| **Edge Compute** | EdgeWorkers | Lambda@Edge |
| **Config Style** | Property Manager JSON | Distribution Config |
| **Best For** | Enterprise, high-traffic | AWS-integrated workloads |

---

## Testing CDN Configuration

```bash
# Check cache headers
curl -I https://yourdomain.com/static/app.js

# Verify cache hit
curl -I https://yourdomain.com/static/app.js | grep -i "x-cache"

# Test API bypass
curl -I https://yourdomain.com/api/v1/health
```

### Expected Headers

**Static Asset (Cache HIT):**
```
HTTP/2 200
cache-control: public, max-age=31536000, immutable
x-cache: Hit from cloudfront
```

**API Request (No Cache):**
```
HTTP/2 200
cache-control: no-store, no-cache, must-revalidate
x-cache: Miss from cloudfront
```
