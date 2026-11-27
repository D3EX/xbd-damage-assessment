# Tijarti — لوحة تحكم التجارة الإلكترونية الجزائرية

A profit & analytics dashboard for Algerian e-commerce sellers.

## Stack
- **Frontend**: Next.js 14 (App Router) + Tailwind CSS + Chart.js
- **Backend**: Node.js + Express + TypeScript
- **Database**: PostgreSQL + Prisma ORM

## Quick Start

### Prerequisites
- Node.js 18+
- PostgreSQL 14+

### 1. Clone & install
```bash
# Install backend deps
cd backend && npm install

# Install frontend deps
cd ../frontend && npm install
```

### 2. Configure environment
```bash
# Backend
cp backend/.env.example backend/.env
# Edit DATABASE_URL and JWT_SECRET

# Frontend
cp frontend/.env.example frontend/.env.local
```

### 3. Setup database
```bash
cd backend
npx prisma migrate dev --name init
npx prisma db seed
```

### 4. Run development
```bash
# Terminal 1 — backend (port 4000)
cd backend && npm run dev

# Terminal 2 — frontend (port 3000)
cd frontend && npm run dev
```

Open [http://localhost:3000](http://localhost:3000)

## Project Structure
```
tijarti/
├── backend/
│   ├── src/
│   │   ├── routes/        # Express routes
│   │   ├── controllers/   # Business logic
│   │   ├── middleware/    # Auth, validation
│   │   ├── models/        # Prisma schema
│   │   └── config/        # DB, env config
│   ├── prisma/
│   │   ├── schema.prisma
│   │   └── seed.ts
│   └── package.json
└── frontend/
    ├── src/
    │   ├── app/           # Next.js App Router pages
    │   ├── components/    # Reusable UI components
    │   ├── lib/           # API client, utils
    │   └── types/         # TypeScript types
    └── package.json
```

## Features
- 📦 Order tracking (pending / delivered / returned)
- 💰 Real profit calculation (price − cost − delivery − return losses)
- 📍 Wilaya performance analytics
- 🔁 Return rate tracking by product & region
- 📈 Daily/weekly/monthly charts
- 👥 Customer insights (repeat buyers, flagged customers)
- 🔐 JWT authentication
