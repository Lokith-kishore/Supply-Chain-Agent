"""
Mock Supply Chain Dataset
Generates realistic supply chain data: products, suppliers, inventory,
orders, and logistics records used as the RAG knowledge base.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any
from datetime import datetime, timedelta
import random

# ── Seed for reproducibility ──────────────────────────────────────────────────
random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Supplier:
    supplier_id: str
    name: str
    country: str
    city: str
    contact_email: str
    phone: str
    reliability_score: float          # 0–1 (higher = more reliable)
    avg_lead_time_days: int
    payment_terms: str
    certifications: List[str]
    categories: List[str]
    active: bool = True

@dataclass
class Product:
    product_id: str
    name: str
    category: str
    subcategory: str
    sku: str
    unit: str
    unit_cost: float
    unit_price: float
    weight_kg: float
    supplier_id: str
    reorder_point: int
    reorder_quantity: int
    shelf_life_days: int | None       # None = non-perishable
    hazmat: bool = False

@dataclass
class InventoryRecord:
    record_id: str
    product_id: str
    warehouse_id: str
    quantity_on_hand: int
    quantity_reserved: int
    quantity_in_transit: int
    last_updated: str
    expiry_date: str | None = None

@dataclass
class Warehouse:
    warehouse_id: str
    name: str
    location: str
    country: str
    capacity_units: int
    current_utilization: float        # 0–1
    type: str                         # distribution / fulfillment / cold-storage

@dataclass
class Order:
    order_id: str
    order_type: str                   # purchase / sales
    status: str
    created_date: str
    expected_date: str
    actual_date: str | None
    supplier_id: str | None
    customer_id: str | None
    warehouse_id: str
    items: List[Dict[str, Any]]       # [{product_id, quantity, unit_price}]
    total_value: float
    priority: str                     # low / medium / high / critical
    notes: str = ""

@dataclass
class LogisticsRecord:
    shipment_id: str
    order_id: str
    carrier: str
    tracking_number: str
    origin: str
    destination: str
    status: str
    departure_date: str
    estimated_arrival: str
    actual_arrival: str | None
    weight_kg: float
    freight_cost: float
    mode: str                         # air / sea / road / rail
    delay_reason: str | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Raw Mock Data
# ─────────────────────────────────────────────────────────────────────────────

SUPPLIERS: List[Supplier] = [
    Supplier("SUP001", "GlobalTech Components", "China", "Shenzhen",
             "orders@globaltech.cn", "+86-755-1234567", 0.92, 14,
             "Net 30", ["ISO 9001", "RoHS"], ["Electronics", "Components"]),
    Supplier("SUP002", "EuroMetal GmbH", "Germany", "Stuttgart",
             "supply@eurometal.de", "+49-711-9876543", 0.97, 7,
             "Net 45", ["ISO 9001", "ISO 14001"], ["Metals", "Raw Materials"]),
    Supplier("SUP003", "AgroFresh India", "India", "Pune",
             "sales@agrofresh.in", "+91-20-55667788", 0.78, 21,
             "Net 15", ["FSSAI", "Organic"], ["Food", "Agriculture"]),
    Supplier("SUP004", "PackPro USA", "USA", "Chicago",
             "info@packpro.com", "+1-312-4445566", 0.88, 5,
             "Net 30", ["FDA", "GMP"], ["Packaging", "Consumables"]),
    Supplier("SUP005", "TechParts Korea", "South Korea", "Seoul",
             "b2b@techparts.kr", "+82-2-33445566", 0.95, 10,
             "Net 30", ["ISO 9001", "CE"], ["Electronics", "Semiconductors"]),
    Supplier("SUP006", "ChemBase Netherlands", "Netherlands", "Rotterdam",
             "orders@chembase.nl", "+31-10-7654321", 0.89, 18,
             "Net 60", ["REACH", "ISO 9001"], ["Chemicals", "Raw Materials"]),
    Supplier("SUP007", "FastLog Mexico", "Mexico", "Monterrey",
             "logistics@fastlog.mx", "+52-81-11223344", 0.81, 8,
             "Net 30", ["C-TPAT"], ["Logistics", "Packaging"]),
    Supplier("SUP008", "PrecisionParts Taiwan", "Taiwan", "Taipei",
             "sales@precisionparts.tw", "+886-2-88991122", 0.93, 12,
             "Net 45", ["ISO 9001", "IATF 16949"], ["Automotive", "Components"]),
]

WAREHOUSES: List[Warehouse] = [
    Warehouse("WH001", "East Coast Hub", "New Jersey, USA", "USA", 50000, 0.73, "distribution"),
    Warehouse("WH002", "West Coast DC", "Los Angeles, USA", "USA", 45000, 0.81, "fulfillment"),
    Warehouse("WH003", "EU Distribution Center", "Frankfurt, Germany", "Germany", 40000, 0.65, "distribution"),
    Warehouse("WH004", "APAC Hub", "Singapore", "Singapore", 35000, 0.78, "distribution"),
    Warehouse("WH005", "Cold Storage Facility", "Rotterdam, Netherlands", "Netherlands", 20000, 0.55, "cold-storage"),
    Warehouse("WH006", "Mexico Regional DC", "Monterrey, Mexico", "Mexico", 25000, 0.69, "fulfillment"),
]

PRODUCTS: List[Product] = [
    # Electronics
    Product("PRD001", "Microcontroller ATmega328", "Electronics", "Microcontrollers",
            "SKU-MCU-001", "unit", 2.50, 5.99, 0.005, "SUP001", 500, 2000, None),
    Product("PRD002", "OLED Display 1.3 inch", "Electronics", "Displays",
            "SKU-DSP-002", "unit", 4.20, 9.99, 0.03, "SUP001", 200, 800, None),
    Product("PRD003", "Li-Ion Battery 3000mAh", "Electronics", "Power",
            "SKU-BAT-003", "unit", 3.80, 8.50, 0.09, "SUP005", 300, 1200, None),
    Product("PRD004", "Bluetooth Module HC-05", "Electronics", "Wireless",
            "SKU-BT-004", "unit", 1.90, 4.50, 0.008, "SUP001", 400, 1500, None),
    Product("PRD005", "Capacitor 100uF", "Electronics", "Passives",
            "SKU-CAP-005", "unit", 0.05, 0.15, 0.001, "SUP005", 5000, 20000, None),
    # Metals
    Product("PRD006", "Aluminum Sheet 1mm 1m×2m", "Metals", "Sheets",
            "SKU-AL-006", "sheet", 18.00, 32.00, 2.7, "SUP002", 50, 200, None),
    Product("PRD007", "Steel Rod 10mm 6m", "Metals", "Rods",
            "SKU-ST-007", "rod", 12.50, 22.00, 4.7, "SUP002", 80, 300, None),
    Product("PRD008", "Copper Wire 1.5mm 100m", "Metals", "Wire",
            "SKU-CU-008", "roll", 35.00, 58.00, 1.5, "SUP002", 30, 120, None),
    # Food & Agriculture
    Product("PRD009", "Organic Wheat Flour 25kg", "Food", "Grains",
            "SKU-WF-009", "bag", 14.00, 22.00, 25.0, "SUP003", 200, 1000, 180, False),
    Product("PRD010", "Sunflower Oil 5L", "Food", "Oils",
            "SKU-SO-010", "bottle", 6.50, 10.00, 4.6, "SUP003", 150, 600, 365, False),
    Product("PRD011", "Basmati Rice 50kg", "Food", "Grains",
            "SKU-BR-011", "bag", 32.00, 48.00, 50.0, "SUP003", 100, 400, 730, False),
    # Packaging
    Product("PRD012", "Corrugated Box 30×20×15cm", "Packaging", "Boxes",
            "SKU-CB-012", "unit", 0.45, 0.90, 0.12, "SUP004", 2000, 10000, None),
    Product("PRD013", "Bubble Wrap Roll 50m", "Packaging", "Protective",
            "SKU-BW-013", "roll", 8.00, 14.00, 0.8, "SUP004", 100, 500, None),
    Product("PRD014", "Packing Tape 48mm 100m", "Packaging", "Tape",
            "SKU-PT-014", "roll", 1.20, 2.50, 0.15, "SUP004", 500, 2000, None),
    # Chemicals
    Product("PRD015", "Industrial Solvent IPA 99%", "Chemicals", "Solvents",
            "SKU-IPA-015", "liter", 2.10, 4.80, 0.786, "SUP006", 200, 800, 1095, True),
    Product("PRD016", "Epoxy Resin 1kg", "Chemicals", "Adhesives",
            "SKU-EP-016", "unit", 12.00, 22.00, 1.05, "SUP006", 80, 320, 730, False),
    # Automotive
    Product("PRD017", "Precision Bearing 6202", "Automotive", "Bearings",
            "SKU-PB-017", "unit", 1.80, 4.20, 0.04, "SUP008", 500, 2000, None),
    Product("PRD018", "O-Ring Kit 50pcs", "Automotive", "Seals",
            "SKU-OR-018", "kit", 3.50, 7.50, 0.02, "SUP008", 200, 800, None),
    Product("PRD019", "Gear 32T Module 1.5", "Automotive", "Gears",
            "SKU-GR-019", "unit", 5.20, 11.00, 0.08, "SUP008", 150, 600, None),
    Product("PRD020", "Hydraulic Seal Set", "Automotive", "Seals",
            "SKU-HS-020", "set", 18.00, 35.00, 0.15, "SUP008", 100, 400, None),
]

def _date(days_offset: int) -> str:
    """Return ISO date string offset from a fixed base date."""
    base = datetime(2026, 9, 1)
    return (base + timedelta(days=days_offset)).strftime("%Y-%m-%d")

INVENTORY: List[InventoryRecord] = [
    # WH001 – East Coast Hub
    InventoryRecord("INV001", "PRD001", "WH001", 1850, 200, 400, _date(0)),
    InventoryRecord("INV002", "PRD002", "WH001", 145,  50,  80,  _date(0)),   # below reorder point!
    InventoryRecord("INV003", "PRD003", "WH001", 720,  100, 150, _date(0)),
    InventoryRecord("INV004", "PRD006", "WH001", 88,   10,  20,  _date(0)),
    InventoryRecord("INV005", "PRD009", "WH001", 180,  40,  0,   _date(0), _date(90)),  # near expiry
    InventoryRecord("INV006", "PRD012", "WH001", 8500, 1000, 2000, _date(0)),
    # WH002 – West Coast DC
    InventoryRecord("INV007", "PRD001", "WH002", 620,  80,  0,   _date(0)),
    InventoryRecord("INV008", "PRD004", "WH002", 380,  60,  200, _date(0)),
    InventoryRecord("INV009", "PRD005", "WH002", 18000,2000, 5000,_date(0)),
    InventoryRecord("INV010", "PRD010", "WH002", 90,   20,  0,   _date(0), _date(200)),  # near expiry
    InventoryRecord("INV011", "PRD013", "WH002", 210,  30,  50,  _date(0)),
    # WH003 – EU Distribution Center
    InventoryRecord("INV012", "PRD006", "WH003", 35,   5,   10,  _date(0)),   # below reorder point!
    InventoryRecord("INV013", "PRD007", "WH003", 110,  15,  20,  _date(0)),
    InventoryRecord("INV014", "PRD015", "WH003", 450,  50,  100, _date(0)),
    InventoryRecord("INV015", "PRD016", "WH003", 55,   10,  0,   _date(0)),   # below reorder point!
    InventoryRecord("INV016", "PRD008", "WH003", 65,   5,   15,  _date(0)),
    # WH004 – APAC Hub
    InventoryRecord("INV017", "PRD001", "WH004", 3200, 400, 600, _date(0)),
    InventoryRecord("INV018", "PRD002", "WH004", 780,  100, 200, _date(0)),
    InventoryRecord("INV019", "PRD005", "WH004", 42000,5000,8000,_date(0)),
    InventoryRecord("INV020", "PRD011", "WH004", 220,  30,  50,  _date(0), _date(400)),
    # WH005 – Cold Storage
    InventoryRecord("INV021", "PRD009", "WH005", 850,  100, 200, _date(0), _date(60)),   # near expiry!
    InventoryRecord("INV022", "PRD010", "WH005", 620,  80,  100, _date(0), _date(120)),
    InventoryRecord("INV023", "PRD011", "WH005", 180,  20,  0,   _date(0), _date(500)),
    # WH006 – Mexico Regional DC
    InventoryRecord("INV024", "PRD017", "WH006", 1800, 200, 300, _date(0)),
    InventoryRecord("INV025", "PRD018", "WH006", 650,  80,  100, _date(0)),
    InventoryRecord("INV026", "PRD019", "WH006", 95,   20,  0,   _date(0)),   # below reorder point!
    InventoryRecord("INV027", "PRD020", "WH006", 88,   10,  20,  _date(0)),   # below reorder point!
    InventoryRecord("INV028", "PRD012", "WH006", 5200, 500, 1000,_date(0)),
]

ORDERS: List[Order] = [
    # Purchase Orders (from suppliers)
    Order("PO001", "purchase", "delivered", _date(-30), _date(-16), _date(-15),
          "SUP001", None, "WH001",
          [{"product_id":"PRD001","quantity":2000,"unit_price":2.50},
           {"product_id":"PRD002","quantity":800,"unit_price":4.20}],
          6360.00, "medium"),
    Order("PO002", "purchase", "in_transit", _date(-10), _date(4), None,
          "SUP002", None, "WH003",
          [{"product_id":"PRD006","quantity":200,"unit_price":18.00},
           {"product_id":"PRD007","quantity":300,"unit_price":12.50}],
          7350.00, "high"),
    Order("PO003", "purchase", "pending", _date(0), _date(21), None,
          "SUP003", None, "WH001",
          [{"product_id":"PRD009","quantity":1000,"unit_price":14.00},
           {"product_id":"PRD010","quantity":600,"unit_price":6.50}],
          17900.00, "medium"),
    Order("PO004", "purchase", "approved", _date(-3), _date(11), None,
          "SUP005", None, "WH002",
          [{"product_id":"PRD003","quantity":1200,"unit_price":3.80},
           {"product_id":"PRD005","quantity":20000,"unit_price":0.05}],
          5560.00, "high"),
    Order("PO005", "purchase", "in_transit", _date(-7), _date(3), None,
          "SUP008", None, "WH006",
          [{"product_id":"PRD017","quantity":2000,"unit_price":1.80},
           {"product_id":"PRD019","quantity":600,"unit_price":5.20}],
          6720.00, "critical"),
    Order("PO006", "purchase", "delayed", _date(-20), _date(-6), None,
          "SUP003", None, "WH005",
          [{"product_id":"PRD009","quantity":500,"unit_price":14.00},
           {"product_id":"PRD011","quantity":400,"unit_price":32.00}],
          19800.00, "high",
          "Port congestion at Chennai causing 10-day delay"),
    # Sales Orders (to customers)
    Order("SO001", "sales", "processing", _date(-2), _date(3), None,
          None, "CUST001", "WH001",
          [{"product_id":"PRD001","quantity":500,"unit_price":5.99},
           {"product_id":"PRD004","quantity":200,"unit_price":4.50}],
          3895.00, "high"),
    Order("SO002", "sales", "shipped", _date(-5), _date(-1), None,
          None, "CUST002", "WH002",
          [{"product_id":"PRD012","quantity":2000,"unit_price":0.90},
           {"product_id":"PRD013","quantity":50,"unit_price":14.00}],
          2500.00, "medium"),
    Order("SO003", "sales", "delivered", _date(-15), _date(-8), _date(-9),
          None, "CUST003", "WH004",
          [{"product_id":"PRD002","quantity":300,"unit_price":9.99},
           {"product_id":"PRD003","quantity":200,"unit_price":8.50}],
          4697.00, "medium"),
    Order("SO004", "sales", "cancelled", _date(-8), _date(-3), None,
          None, "CUST004", "WH003",
          [{"product_id":"PRD015","quantity":100,"unit_price":4.80}],
          480.00, "low",
          "Customer cancelled due to project halt"),
    Order("SO005", "sales", "processing", _date(-1), _date(5), None,
          None, "CUST005", "WH001",
          [{"product_id":"PRD006","quantity":40,"unit_price":32.00},
           {"product_id":"PRD007","quantity":80,"unit_price":22.00}],
          3040.00, "critical"),
    Order("SO006", "sales", "pending", _date(0), _date(7), None,
          None, "CUST006", "WH006",
          [{"product_id":"PRD017","quantity":600,"unit_price":4.20},
           {"product_id":"PRD018","quantity":200,"unit_price":7.50}],
          4020.00, "high"),
]

LOGISTICS: List[LogisticsRecord] = [
    LogisticsRecord("SHP001", "PO001", "DHL Express", "DHLX-8821349",
                    "Shenzhen, CN", "New Jersey, USA", "delivered",
                    _date(-28), _date(-15), _date(-15), 28.5, 380.00, "air"),
    LogisticsRecord("SHP002", "PO002", "Maersk Line", "MSKU-0034521",
                    "Stuttgart, DE", "Frankfurt, DE", "in_transit",
                    _date(-8), _date(5), None, 2100.0, 520.00, "road"),
    LogisticsRecord("SHP003", "PO004", "FedEx", "FEDX-7723310",
                    "Seoul, KR", "Los Angeles, USA", "in_transit",
                    _date(-5), _date(5), None, 185.0, 1240.00, "air"),
    LogisticsRecord("SHP004", "PO005", "Evergreen Shipping", "EGLV-1193847",
                    "Taipei, TW", "Monterrey, MX", "in_transit",
                    _date(-7), _date(8), None, 310.0, 890.00, "sea"),
    LogisticsRecord("SHP005", "PO006", "MSC Shipping", "MSCU-4482011",
                    "Chennai, IN", "Rotterdam, NL", "delayed",
                    _date(-18), _date(-5), None, 950.0, 1650.00, "sea",
                    "Port congestion at Chennai – rescheduled +10 days"),
    LogisticsRecord("SHP006", "SO001", "UPS Ground", "1Z9999W9012345678",
                    "New Jersey, USA", "Boston, USA", "in_transit",
                    _date(-1), _date(3), None, 4.5, 28.00, "road"),
    LogisticsRecord("SHP007", "SO002", "FedEx", "FEDX-8834421",
                    "Los Angeles, USA", "Phoenix, USA", "delivered",
                    _date(-4), _date(-1), _date(-1), 242.0, 185.00, "road"),
    LogisticsRecord("SHP008", "SO003", "Singapore Post", "SG-PP-3394821",
                    "Singapore", "Tokyo, JP", "delivered",
                    _date(-13), _date(-7), _date(-9), 32.8, 95.00, "air"),
    LogisticsRecord("SHP009", "SO005", "DHL Express", "DHLX-9934812",
                    "New Jersey, USA", "Detroit, USA", "processing",
                    _date(0), _date(5), None, 168.0, 155.00, "road"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Knowledge Base Documents
# These rich-text documents are chunked and embedded for RAG retrieval.
# ─────────────────────────────────────────────────────────────────────────────

KNOWLEDGE_BASE_DOCS = [
    {
        "doc_id": "KB001",
        "title": "Inventory Reorder Policy",
        "category": "inventory",
        "content": (
            "Inventory Reorder Policy: When the quantity on hand for any product drops at or "
            "below its reorder point, a purchase order must be raised within 24 hours. "
            "The standard reorder quantity should be used unless demand forecasting suggests "
            "a larger batch is economical. Critical items (priority=critical) must be reordered "
            "immediately. Reorder approval is required from the warehouse manager for orders "
            "exceeding $10,000. Products close to expiry (within 30 days) should be flagged "
            "for clearance pricing rather than reorder. Lead times must be factored into reorder "
            "timing to prevent stockouts."
        )
    },
    {
        "doc_id": "KB002",
        "title": "Supplier Evaluation Criteria",
        "category": "supplier",
        "content": (
            "Supplier Evaluation: Suppliers are scored on reliability (on-time delivery rate), "
            "quality (defect rate), cost competitiveness, and responsiveness. A reliability score "
            "above 0.90 is preferred for critical components. Suppliers with scores below 0.75 "
            "are placed on a watch list and reviewed quarterly. Certifications such as ISO 9001, "
            "ISO 14001, and REACH compliance are required for certain product categories. "
            "Payment terms range from Net 15 to Net 60. Preferred suppliers offer Net 30 or better. "
            "Dual-sourcing is recommended for all critical components to reduce single-supplier risk."
        )
    },
    {
        "doc_id": "KB003",
        "title": "Logistics and Shipping Guidelines",
        "category": "logistics",
        "content": (
            "Logistics Guidelines: Air freight is used for high-value, time-sensitive, or "
            "lightweight shipments (typically <500 kg). Sea freight is preferred for bulk, "
            "heavy, or non-urgent shipments to reduce cost. Road transport handles last-mile "
            "and regional distribution. Rail is used for large domestic bulk shipments. "
            "All shipments must have a tracking number and carrier assignment before dispatch. "
            "Delayed shipments (>2 days past ETA) must be escalated to the logistics manager. "
            "Hazardous materials (hazmat=True) require special carrier certification and labeling. "
            "Cold-chain items must maintain 2–8°C throughout transport."
        )
    },
    {
        "doc_id": "KB004",
        "title": "Order Processing Workflow",
        "category": "order",
        "content": (
            "Order Workflow: Purchase orders follow the states: pending → approved → in_transit → "
            "delivered. Sales orders follow: pending → processing → shipped → delivered. "
            "Orders can be cancelled at any state except delivered. Delayed orders must have a "
            "delay reason documented. Critical priority orders bypass standard queue and are "
            "processed within 2 hours. Order values above $50,000 require CFO approval. "
            "Each order must be associated with a warehouse and have all line items confirmed "
            "against available inventory before approval."
        )
    },
    {
        "doc_id": "KB005",
        "title": "Warehouse Capacity Management",
        "category": "warehouse",
        "content": (
            "Warehouse Capacity: Each warehouse has a maximum capacity in units. Utilization "
            "above 85% triggers an overflow alert, and incoming shipments may be re-routed to "
            "alternate warehouses. Cold storage (WH005) is reserved for perishable food and "
            "temperature-sensitive chemicals. Distribution centers handle bulk inbound; "
            "fulfillment centers handle outbound retail orders. Inventory audits are conducted "
            "monthly. Items with zero movement for 90+ days are classified as slow-moving stock "
            "and reviewed for liquidation."
        )
    },
    {
        "doc_id": "KB006",
        "title": "Risk Management in Supply Chain",
        "category": "risk",
        "content": (
            "Supply Chain Risk Management: Key risks include supplier concentration (single-source "
            "dependency), port congestion, customs delays, demand volatility, and natural disasters. "
            "Mitigation strategies include maintaining safety stock of 2–4 weeks for critical items, "
            "diversifying supplier base geographically, using forward contracts for commodities, "
            "and maintaining relationships with 3PL backup carriers. Geopolitical risks in "
            "specific regions (e.g., Taiwan Strait) require contingency sourcing plans. "
            "All risk events must be logged and reviewed in the quarterly risk assessment."
        )
    },
    {
        "doc_id": "KB007",
        "title": "KPIs and Performance Metrics",
        "category": "analytics",
        "content": (
            "Supply Chain KPIs: On-Time Delivery Rate (target: >95%), Perfect Order Rate (target: >98%), "
            "Inventory Turnover Ratio (target: 8–12x annually), Days Sales Outstanding (target: <45 days), "
            "Supplier Lead Time Compliance (target: >90%), Freight Cost per Unit (benchmark varies by mode), "
            "Warehouse Utilization (target: 70–85%), Order Cycle Time (target: <3 days for standard). "
            "KPIs are reviewed monthly by the supply chain manager and reported to the executive team quarterly."
        )
    },
    {
        "doc_id": "KB008",
        "title": "Procurement Policy",
        "category": "procurement",
        "content": (
            "Procurement Policy: All purchases above $500 require at least two supplier quotes. "
            "Purchases above $5,000 require three quotes and manager approval. Purchases above "
            "$25,000 require a formal RFQ process. Preferred suppliers (reliability > 0.90) may "
            "be awarded contracts without competitive bidding for routine replenishments. "
            "Emergency procurement (critical stockout) may bypass standard process with VP approval. "
            "All procurement activities must be logged in the ERP system with PO numbers."
        )
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Build lookup dicts
# ─────────────────────────────────────────────────────────────────────────────

def get_all_data() -> Dict[str, Any]:
    """Return the complete mock dataset as a structured dictionary."""
    return {
        "suppliers": {s.supplier_id: s for s in SUPPLIERS},
        "products":  {p.product_id: p for p in PRODUCTS},
        "inventory": {i.record_id: i for i in INVENTORY},
        "warehouses":{w.warehouse_id: w for w in WAREHOUSES},
        "orders":    {o.order_id: o for o in ORDERS},
        "logistics": {l.shipment_id: l for l in LOGISTICS},
        "knowledge_base": KNOWLEDGE_BASE_DOCS,
    }


def get_low_stock_items() -> List[Dict[str, Any]]:
    """Return inventory records where qty_on_hand <= reorder_point."""
    product_map = {p.product_id: p for p in PRODUCTS}
    low = []
    for rec in INVENTORY:
        product = product_map.get(rec.product_id)
        if product and rec.quantity_on_hand <= product.reorder_point:
            low.append({
                "record_id":   rec.record_id,
                "product_id":  rec.product_id,
                "product_name":product.name,
                "warehouse_id":rec.warehouse_id,
                "on_hand":     rec.quantity_on_hand,
                "reorder_point":product.reorder_point,
                "reorder_qty": product.reorder_quantity,
                "supplier_id": product.supplier_id,
            })
    return low


def get_near_expiry_items(days_threshold: int = 60) -> List[Dict[str, Any]]:
    """Return perishable inventory items expiring within `days_threshold` days."""
    base = datetime(2026, 9, 1)
    product_map = {p.product_id: p for p in PRODUCTS}
    near_expiry = []
    for rec in INVENTORY:
        if rec.expiry_date:
            exp = datetime.strptime(rec.expiry_date, "%Y-%m-%d")
            days_left = (exp - base).days
            if days_left <= days_threshold:
                product = product_map.get(rec.product_id)
                near_expiry.append({
                    "record_id":   rec.record_id,
                    "product_id":  rec.product_id,
                    "product_name":product.name if product else "Unknown",
                    "warehouse_id":rec.warehouse_id,
                    "quantity":    rec.quantity_on_hand,
                    "expiry_date": rec.expiry_date,
                    "days_left":   days_left,
                })
    return near_expiry


def get_delayed_shipments() -> List[LogisticsRecord]:
    """Return all shipments with status=delayed."""
    return [l for l in LOGISTICS if l.status == "delayed"]


def get_supplier_by_id(supplier_id: str) -> Supplier | None:
    return next((s for s in SUPPLIERS if s.supplier_id == supplier_id), None)


def get_product_by_id(product_id: str) -> Product | None:
    return next((p for p in PRODUCTS if p.product_id == product_id), None)
