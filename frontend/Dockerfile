FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build
# App.jsx appelle http://127.0.0.1:8000 : dans l'image on passe par le proxy nginx (/predict)
RUN sed -i 's#http://127.0.0.1:8000/predict#/predict#g' dist/assets/*.js

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
